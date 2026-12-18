"""Run a function over many files: parallel, retrying, isolated from crashes, resumable.

  python -m scripts.archive.batch scan [--datasets ...] [--limit N] [--force]
  python -m scripts.archive.batch parse [--datasets ...] [--sample N | --all]
  python -m scripts.archive.batch report

`scan` skips files whose size, modification time and scanner version are unchanged and whose
last result was not a failure. Stopping it at any time loses at most one uncommitted batch.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import random
import sys
import time

from scripts.archive import integrity
from scripts.archive.config import PROJECT_ROOT, load_config
from scripts.archive.reader import iter_structure_files, structure_id
from scripts.archive.registry import Registry, relative


@dataclass
class Result:
    item: tuple
    value: object = None
    error: str = ""
    detail: str = ""
    attempts: int = 1


def _attempt(function, item, retries: int, backoff: float) -> Result:
    """Worker side. Only operating-system errors are retried; bad content stays bad."""
    for attempt in range(1, retries + 2):
        try:
            return Result(item, function(*item), attempts=attempt)
        except integrity.CORRUPT + (FileNotFoundError,) as exc:
            problem = exc
            break
        except OSError as exc:
            problem = exc
            if attempt <= retries:
                time.sleep(backoff * 2 ** (attempt - 1))
        except Exception as exc:
            problem = exc
            break
    return Result(item, None, type(problem).__name__, str(problem), attempt)


def run_batch(function, items, workers: int, retries: int = 3, backoff: float = 0.5):
    """Yield one Result per item, in completion order.

    A worker killed by the system (for example out of memory) breaks the whole pool. The items
    in flight are then repeated one at a time, so only the responsible item is reported failed.
    """
    queue, suspects = iter(items), []
    exhausted = False
    while not exhausted or suspects:
        if suspects:
            item = suspects.pop()
            with ProcessPoolExecutor(1) as pool:
                try:
                    result = pool.submit(_attempt, function, item, retries, backoff).result()
                except BrokenProcessPool:
                    result = Result(item, None, "WorkerCrashed", "worker process died (out of memory?)")
            yield result
            continue
        running = {}
        pool = ProcessPoolExecutor(workers)
        try:
            while True:
                while not exhausted and len(running) < workers * 4:
                    try:
                        item = next(queue)
                    except StopIteration:
                        exhausted = True
                        break
                    try:
                        running[pool.submit(_attempt, function, item, retries, backoff)] = item
                    except BrokenProcessPool:
                        suspects.append(item)
                        break
                if not running:
                    break
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    item = running.pop(future)
                    try:
                        result = future.result()
                    except BrokenProcessPool:
                        suspects.append(item)
                    else:
                        yield result
                if suspects:
                    for future, item in running.items():
                        # The pool is dead, but a result may have arrived just before.
                        try:
                            result = future.result()
                        except BrokenProcessPool:
                            suspects.append(item)
                        else:
                            yield result
                    break
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def check_download(dataset, files) -> tuple[dict, dict]:
    """Compare the directory with the downloader's ids.txt and manifest.csv.

    Returns provenance facts and {PDB ID: problem}.
    """
    on_disk = {structure_id(p).upper(): p.stat().st_size for p in files}
    provenance = {"files": len(on_disk), "expected_files": dataset.expected_files}
    problems: dict[str, str] = {}
    ids_file, manifest = dataset.path / "ids.txt", dataset.path / "manifest.csv"
    if ids_file.is_file():
        ids = set(ids_file.read_text(encoding="utf-8").split())
        provenance |= {"ids_sha256": _sha256(ids_file), "ids": len(ids)}
        problems |= {i: "listed in ids.txt but not on disk" for i in ids - set(on_disk)}
        problems |= {i: "on disk but not in ids.txt" for i in set(on_disk) - ids}
    if manifest.is_file():
        with manifest.open(encoding="utf-8", newline="") as handle:
            rows = {r["pdb_id"]: r for r in csv.DictReader(handle)}
        finished = datetime.fromtimestamp(manifest.stat().st_mtime, timezone.utc)
        provenance |= {"manifest_sha256": _sha256(manifest), "manifest_rows": len(rows),
                       "downloaded": finished.isoformat(timespec="seconds")}
        for name, size in on_disk.items():
            row = rows.get(name)
            if row is None:
                problems.setdefault(name, "on disk but not in manifest.csv")
            elif row["status"] not in {"ok", "skipped"} or int(row["bytes"]) != size:
                problems.setdefault(name, f"manifest says {row['status']}, {row['bytes']} bytes; disk has {size}")
    return provenance, problems


def scan(config, names, limit=0, force=False, workers=0, quiet=False) -> dict:
    settings = config.batch
    with Registry(config.registry) as registry:
        run = registry.start_run("scan", {"datasets": names, "limit": limit, "force": force,
                                          "config_sha256": _sha256(config.file),
                                          "scanner_version": integrity.SCANNER_VERSION})
        items, owner, summary = [], {}, {}
        for name in names:
            dataset = config.dataset(name)
            files = iter_structure_files(dataset.path, ("mmcif",))
            provenance, problems = check_download(dataset, files)
            provenance["downloader_sha256"] = _sha256(PROJECT_ROOT / "01_raw_data/rcsb/download_pdb_complexes.py")
            registry.record_dataset(dataset, provenance)
            for pdb_id, problem in sorted(problems.items()):
                registry.record_failure(run, dataset.path / pdb_id, "inventory", "inventory_mismatch", problem)
            missing = registry.mark_missing(run, name, {relative(p) for p in files})
            known = {} if force else registry.fingerprints(name)
            pending = []
            for path in files:
                info = path.stat()
                if known.get(relative(path)) != (info.st_size, info.st_mtime_ns, integrity.SCANNER_VERSION):
                    pending.append(path)
                    owner[path] = name
            skipped = len(files) - len(pending)
            pending = pending[:limit] if limit else pending
            items += [(path, dataset.expected) for path in pending]
            summary[name] = Counter(files=len(files), unchanged=skipped, inventory_mismatch=len(problems),
                                    newly_missing=missing)
        registry.db.commit()
        started = time.monotonic()
        results = run_batch(integrity.inspect_file, items, workers or config.workers,
                            settings["retries"], settings["backoff_seconds"])
        for count, result in enumerate(results, 1):
            path = result.item[0]
            record = result.value or {"pdb_id": structure_id(path).upper(), "warnings": {},
                                      "errors": {result.error: result.detail}}
            status = registry.record_file(run, owner[path], path, record, integrity.SCANNER_VERSION, result.attempts)
            summary[owner[path]][status] += 1
            if count % settings["commit_every"] == 0 or count == len(items):
                registry.db.commit()
                if not quiet:
                    print(f"[scan] {count}/{len(items)} {time.monotonic() - started:.0f}s", flush=True)
        summary = {name: dict(counts) for name, counts in summary.items()}
        registry.finish_run(run, summary)
    return summary


def parse(config, names, sample=250, seed=42, workers=0, quiet=False, ids=()) -> dict:
    """Full Biopython parse of valid files; sample=0 means every file not parsed yet."""
    ids = {i.upper() for i in ids}
    limit_bytes = config.batch["parse_max_mb"] * 1_000_000
    with Registry(config.registry) as registry:
        run = registry.start_run("parse", {"datasets": names, "sample": sample, "seed": seed, "ids": sorted(ids),
                                           "parse_max_mb": config.batch["parse_max_mb"]})
        items, owner, summary = [], {}, {}
        for name in names:
            rows = [r for r in registry.entries(name) if not ids or r["pdb_id"] in ids]
            chosen = random.Random(seed).sample(rows, min(sample, len(rows))) if sample and not ids else rows
            done = {(r["path"], r["sha256"]) for r in registry.rows("SELECT path,sha256 FROM parses WHERE status='ok'")}
            summary[name] = Counter(selected=len(chosen))
            for row in chosen:
                if (row["path"], row["sha256"]) in done:
                    summary[name]["unchanged"] += 1
                elif row["size"] > limit_bytes:
                    registry.record_parse(run, row["path"], row["sha256"], "skipped", detail="over parse_max_mb")
                    summary[name]["skipped"] += 1
                else:
                    items.append((PROJECT_ROOT / row["path"],))
                    owner[items[-1][0]] = row
        started = time.monotonic()
        results = run_batch(integrity.parse_file, items, workers or config.batch["parse_workers"],
                            config.batch["retries"], config.batch["backoff_seconds"])
        for count, result in enumerate(results, 1):
            row = owner[result.item[0]]
            value, error, detail = result.value, result.error, result.detail
            status = "failed" if error else "ok"
            registry.record_parse(run, row["path"], row["sha256"], status, value,
                                  f"{error}: {detail}" if error else
                                  "defaulted " + ", ".join(value["defaulted"]) if value["defaulted"] else "")
            if error:
                registry.record_failure(run, result.item[0], "parse", error, detail, result.attempts)
            summary[row["dataset"]][status] += 1
            if count % 50 == 0 or count == len(items):
                registry.db.commit()
                if not quiet:
                    print(f"[parse] {count}/{len(items)} {time.monotonic() - started:.0f}s", flush=True)
        summary = {name: dict(counts) for name, counts in summary.items()}
        registry.finish_run(run, summary)
    return summary


def main(argv=None) -> int:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("scan", "parse", "report"):
        command = commands.add_parser(name)
        command.add_argument("--datasets", nargs="+", choices=list(config.datasets), default=list(config.datasets))
        if name != "report":
            command.add_argument("--workers", type=int, default=0, help="0 = value from archive.toml")
    commands.choices["scan"].add_argument("--limit", type=int, default=0, help="new files per dataset; 0 = all")
    commands.choices["scan"].add_argument("--force", action="store_true", help="re-hash unchanged files too")
    commands.choices["parse"].add_argument("--sample", type=int, default=250, help="files per dataset")
    commands.choices["parse"].add_argument("--all", action="store_true", help="every file (hours)")
    commands.choices["parse"].add_argument("--ids", nargs="+", default=(), help="only these PDB IDs")
    args = parser.parse_args(argv)
    if args.command == "scan":
        print(scan(config, args.datasets, args.limit, args.force, args.workers))
        return 0
    if args.command == "parse":
        print(parse(config, args.datasets, 0 if args.all else args.sample, workers=args.workers, ids=args.ids))
        return 0
    from scripts.archive.report import write_report

    passed, file = write_report(config, args.datasets)
    print(f"{'PASS' if passed else 'FAIL'}: {file}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
