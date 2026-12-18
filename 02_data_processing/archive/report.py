"""Acceptance report of the raw archive, computed from the registry and the files on disk."""
from __future__ import annotations

from collections import Counter
import json

from scripts.archive import integrity
from scripts.archive.batch import check_download
from scripts.archive.config import PROJECT_ROOT
from scripts.archive.reader import iter_structure_files
from scripts.archive.registry import Registry, now, relative


def summarize(config, names) -> dict:
    datasets, problems = {}, []
    with Registry(config.registry, readonly=True) as registry:
        for name in names:
            dataset = config.dataset(name)
            files = iter_structure_files(dataset.path, ("mmcif",))
            rows = {r["path"]: r for r in registry.rows("SELECT * FROM files WHERE dataset=?", (name,))}
            stale = 0
            for path in files:
                row, info = rows.get(relative(path)), path.stat()
                current = row and (row["size"], row["mtime_ns"], row["scanner_version"]) == (
                    info.st_size, info.st_mtime_ns, integrity.SCANNER_VERSION)
                stale += not current and not (row and row["status"] == "failed")
            status = Counter(r["status"] for r in rows.values())
            codes = Counter(code for r in rows.values() for field in ("errors", "warnings")
                            for code in json.loads(r[field]))
            _, inventory = check_download(dataset, files)
            parses = Counter(r["status"] for r in registry.rows(
                "SELECT p.status FROM parses p JOIN files f USING(path) WHERE f.dataset=? AND p.sha256=f.sha256",
                (name,)))
            lost = registry.rows(
                "SELECT count(*) FROM parses p JOIN files f USING(path) WHERE f.dataset=? AND p.sha256=f.sha256 "
                "AND p.status='ok' AND p.atoms+p.unnumbered_atoms<>f.atom_rows", (name,))[0][0]
            checks = {
                "file count": dataset.expected_files in (None, len(files)),
                "ids.txt and manifest.csv agree with disk": not inventory,
                "every file scanned in its current state": stale == 0,
                "no failed or missing file": not status["failed"] and not status["missing"],
                "no failed full parse": not parses["failed"],
                "full parse accounts for every atom row": lost == 0,
            }
            datasets[name] = {
                "files": len(files), "expected_files": dataset.expected_files,
                "bytes": sum(r["size"] or 0 for r in rows.values()),
                "uncompressed_bytes": sum(r["content_bytes"] or 0 for r in rows.values()),
                "status": dict(status), "issue_codes": dict(codes), "not_scanned": stale,
                "inventory_mismatch": len(inventory), "full_parse": dict(parses), "parse_atom_mismatch": lost, "checks": checks,
                "passed": all(checks.values()),
            }
            problems += [{"dataset": name, "pdb_id": r["pdb_id"], "status": r["status"],
                          "errors": json.loads(r["errors"]), "warnings": json.loads(r["warnings"])}
                         for r in rows.values() if r["status"] != "ok"]
        marks = ",".join("?" * len(names))
        shared = registry.rows(
            f"SELECT a.dataset AS a, b.dataset AS b, count(*) AS entries, sum(a.content_sha256=b.content_sha256) AS same "
            f"FROM files a JOIN files b ON a.pdb_id=b.pdb_id AND a.dataset<b.dataset "
            f"WHERE a.dataset IN ({marks}) AND b.dataset IN ({marks}) GROUP BY 1,2", (*names, *names))
    return {"generated": now(), "scanner_version": integrity.SCANNER_VERSION, "datasets": datasets,
            "shared_entries": [dict(r) for r in shared], "problems": problems}


def write_report(config, names):
    data = summarize(config, names)
    config.report_dir.mkdir(parents=True, exist_ok=True)
    (config.report_dir / "archive_report.json").write_text(
        json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    # Datasets with a declared size are the delivery; the others are listed for information.
    passed = all(d["passed"] for d in data["datasets"].values() if d["expected_files"])
    lines = ["# Raw archive acceptance", "", f"Generated {data['generated']}. Result: **{'PASS' if passed else 'FAIL'}**.", "",
             "| Dataset | Files | Expected | GB | ok | warning | failed | Full parse ok / failed / skipped |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, d in data["datasets"].items():
        s, p = d["status"], d["full_parse"]
        lines.append(f"| {name} | {d['files']} | {d['expected_files'] or '-'} | {d['bytes'] / 1e9:.2f} | {s.get('ok', 0)} | "
                     f"{s.get('warning', 0)} | {s.get('failed', 0)} | {p.get('ok', 0)} / {p.get('failed', 0)} / {p.get('skipped', 0)} |")
    failed = [f"- {name}: {check}" for name, d in data["datasets"].items() for check, ok in d["checks"].items() if not ok]
    lines += ["", "## Failed checks", "", *(failed or ["None."]), "", "## Entries present in two datasets", ""]
    lines += [f"- {s['a']} / {s['b']}: {s['entries']} entries, {s['same']} with identical content"
              for s in data["shared_entries"]] or ["None."]
    lines += ["", "## Files with errors or warnings", ""]
    shown = data["problems"][:200]
    lines += [f"- {p['dataset']} {p['pdb_id']} ({p['status']}): " + "; ".join(
        f"{k}: {v}" for k, v in {**p["errors"], **p["warnings"]}.items()) for p in shown] or ["None."]
    if len(data["problems"]) > len(shown):
        lines.append(f"- {len(data['problems']) - len(shown)} more in archive_report.json")
    file = config.report_dir / "archive_report.md"
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return passed, file.relative_to(PROJECT_ROOT) if file.is_relative_to(PROJECT_ROOT) else file
