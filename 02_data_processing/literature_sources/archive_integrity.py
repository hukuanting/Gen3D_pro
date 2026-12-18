"""Byte-level integrity ledger for the original archives, without molecular content."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sqlite3
import stat
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2] / "01_raw_data"
LEDGER = ROOT / "bibliography" / "archive_integrity.sqlite3"
SOURCES = ("finetune", "rcsb")
# complexes_by_type was downloaded after this ledger and is covered by scripts.archive.registry.
IGNORE = {"finetune/alphafold_server/chrome_profiles", "rcsb/complexes_by_type", "rcsb/download.log"}
CODE_FILES = {
    "finetune/alphafold_server/af3_super_automation.py",
    "finetune/alphafold_server/prepare_af3_inputs.py",
    "rcsb/download_pdb_complexes.py",
}


def paths() -> list[Path]:
    pending = [ROOT / src for src in SOURCES]
    files = []
    while pending:
        path = pending.pop()
        name = path.relative_to(ROOT).as_posix()
        if name in IGNORE or name in CODE_FILES:
            continue
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError("Unexpected reparse point, refusing to follow it")
        if stat.S_ISDIR(info.st_mode):
            pending.extend(path.iterdir())
        elif stat.S_ISREG(info.st_mode):
            files.append(path)
        else:
            raise ValueError("Unexpected file type")
    return sorted(files)


@dataclass(frozen=True)
class Fingerprint:
    key: str
    source: str
    content: str
    size: int


def get_fingerprint(path: Path) -> Fingerprint:
    name = path.relative_to(ROOT).as_posix()
    key = hashlib.sha256(name.encode("utf-8")).hexdigest()
    checksum = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        while block := stream.read(2 ** 20):
            total += len(block)
            checksum.update(block)
        after = os.fstat(stream.fileno())
    if (before.st_size != total or after.st_size != total or
            before.st_mtime_ns != after.st_mtime_ns or path.stat().st_mtime_ns != after.st_mtime_ns):
        raise RuntimeError("Archive changed during read")
    return Fingerprint(key, name.split("/", 1)[0], checksum.hexdigest(), total)


def records():
    names = paths()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, item in enumerate(pool.map(get_fingerprint, names), 1):
            if i % 2500 == 0 or i == len(names):
                print("Hashed", i, "/", len(names), flush=True)
            yield item.key, item.source, item.content, item.size
    if paths() != names:
        raise RuntimeError("Archive membership changed during read")


def stats(db: sqlite3.Connection) -> dict:
    total, length, distinct, empty = db.execute(
        "SELECT count(*), sum(bytes), count(distinct sha256), sum(bytes=0) FROM files"
    ).fetchone()
    groups, shared, redundant = db.execute(
        "SELECT count(*), sum(sources>1), sum(extra_bytes) FROM duplicates"
    ).fetchone()
    return {"files": total, "bytes": length, "empty": empty, "distinct": distinct,
            "extra_copies": total - distinct, "duplicate_groups": groups,
            "cross_source_groups": shared, "duplicate_logical_bytes": redundant}


def compare_copies(db: sqlite3.Connection) -> dict:
    """Reopen every duplicate and verify content separately from its digest."""
    keys = dict(db.execute("SELECT path_sha256,sha256 FROM files JOIN duplicates USING(sha256)"))
    originals = {}
    seen = set()
    hard_links = comparisons = extra_bytes = 0
    for path in paths():
        key = hashlib.sha256(path.relative_to(ROOT).as_posix().encode("utf-8")).hexdigest()
        digest = keys.pop(key, None)
        if digest is None:
            continue
        info = path.stat()
        token = info.st_dev, info.st_ino
        if not info.st_ino:
            raise ValueError("File identity not supported on this filesystem")
        if digest in originals:
            with originals[digest].open("rb") as left, path.open("rb") as right:
                while True:
                    block = left.read(524288)
                    if block != right.read(524288):
                        raise ValueError("Duplicate bytes differ")
                    if not block:
                        break
            comparisons += 1
            if token in seen:
                hard_links += 1
            else:
                extra_bytes += info.st_size
        else:
            originals[digest] = path
        seen.add(token)
    if keys or comparisons != stats(db)["extra_copies"]:
        raise ValueError("Incomplete duplicate comparison")
    return {"byte_identical_copies": comparisons, "hard_links": hard_links,
            "distinct_copy_logical_bytes": extra_bytes}


def build() -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LEDGER.parent) as tmp:
        dest = Path(tmp) / LEDGER.name
        db = sqlite3.connect(dest)
        try:
            db.executescript("""
            CREATE TABLE files(path_sha256 TEXT PRIMARY KEY, source TEXT NOT NULL,
               sha256 TEXT NOT NULL, bytes INTEGER CHECK(bytes >= 0) NOT NULL) WITHOUT ROWID;
            CREATE INDEX files_by_hash ON files(sha256);
            CREATE VIEW duplicates AS
              SELECT sha256, count(*) AS copies, count(distinct source) AS sources,
                     max(bytes) * (count(*)-1) AS extra_bytes
              FROM files GROUP BY sha256 HAVING count(*) > 1;
            """)
            db.executemany("INSERT INTO files VALUES (?,?,?,?)", records())
            db.commit()
            if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise RuntimeError("Invalid checksum database")
            print(stats(db))
        finally:
            db.close()
        os.replace(dest, LEDGER)


def verify() -> None:
    db = sqlite3.connect(LEDGER.as_uri() + "?mode=ro", uri=True)
    try:
        expected = {k: (src, digest, size) for k, src, digest, size in db.execute("SELECT * FROM files")}
        for key, src, digest, size in records():
            if expected.pop(key, None) != (src, digest, size):
                raise ValueError("Archive content differs from saved snapshot")
        if expected:
            raise ValueError("Missing archive members")
        print("All archive hashes verified.", stats(db))
        print("Full binary comparison:", compare_copies(db))
    finally:
        db.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--build"]:
        build()
    elif sys.argv[1:] == ["--verify"]:
        verify()
    else:
        raise SystemExit("Specify --build or --verify")
