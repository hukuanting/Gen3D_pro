"""SQLite index of the raw archive: identity, provenance, version, checksum and failures.

Only the main process writes. Raw files are never modified; the database lives outside the
dataset directories. `failures` and `versions` are append-only, so earlier problems and replaced
files stay traceable after a later run succeeds.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from scripts.archive.config import PROJECT_ROOT

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
  run_id INTEGER PRIMARY KEY, command TEXT NOT NULL, parameters TEXT NOT NULL,
  started TEXT NOT NULL, finished TEXT, summary TEXT);
CREATE TABLE IF NOT EXISTS datasets(
  dataset TEXT PRIMARY KEY, path TEXT NOT NULL, source TEXT NOT NULL, provenance TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS files(
  path TEXT PRIMARY KEY, dataset TEXT NOT NULL, pdb_id TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('ok','warning','failed','missing')),
  size INTEGER, mtime_ns INTEGER, sha256 TEXT, content_sha256 TEXT, content_bytes INTEGER,
  entry_id TEXT, revision TEXT, revision_date TEXT, release_date TEXT, method TEXT,
  n_protein INTEGER, n_dna INTEGER, n_rna INTEGER, n_hybrid INTEGER, n_other INTEGER,
  atom_rows INTEGER, errors TEXT NOT NULL DEFAULT '{}', warnings TEXT NOT NULL DEFAULT '{}',
  scanner_version INTEGER NOT NULL, run_id INTEGER NOT NULL REFERENCES runs);
CREATE INDEX IF NOT EXISTS files_by_entry ON files(pdb_id, dataset);
CREATE INDEX IF NOT EXISTS files_by_content ON files(content_sha256);
CREATE TABLE IF NOT EXISTS versions(
  path TEXT NOT NULL, sha256 TEXT, revision TEXT, size INTEGER, run_id INTEGER NOT NULL,
  replaced_by_run INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS failures(
  path TEXT NOT NULL, stage TEXT NOT NULL, error TEXT NOT NULL, detail TEXT NOT NULL,
  attempts INTEGER NOT NULL, run_id INTEGER NOT NULL REFERENCES runs, time TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS failures_by_path ON failures(path);
CREATE TABLE IF NOT EXISTS parses(
  path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('ok','failed','skipped')),
  models INTEGER, chains INTEGER, atoms INTEGER, detail TEXT NOT NULL DEFAULT '',
  run_id INTEGER NOT NULL REFERENCES runs, unnumbered_atoms INTEGER NOT NULL DEFAULT 0);
"""
FIELDS = ("size", "mtime_ns", "sha256", "content_sha256", "content_bytes", "entry_id", "revision",
          "revision_date", "release_date", "method", "n_protein", "n_dna", "n_rna", "n_hybrid",
          "n_other", "atom_rows")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def relative(path) -> str:
    """Project-relative POSIX path; files outside the project keep an absolute path."""
    path = Path(path)
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


class Registry:
    def __init__(self, file, readonly: bool = False):
        self.file = Path(file)
        if readonly:
            self.db = sqlite3.connect(self.file.resolve().as_uri() + "?mode=ro", uri=True)
        else:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.file)
            self.db.executescript(SCHEMA)
        self.db.row_factory = sqlite3.Row

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        (self.db.rollback if kind else self.db.commit)()
        self.db.close()

    def rows(self, query: str, args=()) -> list[sqlite3.Row]:
        return self.db.execute(query, args).fetchall()

    def start_run(self, command: str, parameters: dict) -> int:
        run = self.db.execute("INSERT INTO runs(command,parameters,started) VALUES (?,?,?)",
                              (command, json.dumps(parameters, sort_keys=True), now())).lastrowid
        self.db.commit()
        return run

    def finish_run(self, run: int, summary: dict) -> None:
        self.db.execute("UPDATE runs SET finished=?, summary=? WHERE run_id=?",
                        (now(), json.dumps(summary, sort_keys=True), run))
        self.db.commit()

    def relocate(self, old: str, new: str) -> None:
        """Follow a directory that was moved; checksums are kept so the new copy can be verified."""
        run = self.start_run("relocate", {"old": old, "new": new})
        for table in ("files", "parses", "failures", "versions"):
            self.db.execute(f"UPDATE {table} SET path=? || substr(path, ?) WHERE substr(path, 1, ?)=?",
                            (new, len(old) + 1, len(old), old))
        self.finish_run(run, {})

    def record_dataset(self, dataset, provenance: dict) -> None:
        # The downloader may be edited later; keep the hash recorded first for this download.
        for row in self.rows("SELECT provenance FROM datasets WHERE dataset=?", (dataset.name,)):
            earlier = json.loads(row["provenance"])
            if earlier.get("manifest_sha256") == provenance.get("manifest_sha256"):
                provenance = {**provenance, "downloader_sha256": earlier.get("downloader_sha256")}
        self.db.execute("INSERT OR REPLACE INTO datasets VALUES (?,?,?,?)",
                        (dataset.name, relative(dataset.path), dataset.source,
                         json.dumps(provenance, sort_keys=True)))

    def fingerprints(self, dataset: str) -> dict[str, tuple]:
        """path -> (size, mtime_ns, scanner_version) of files that need no new scan."""
        return {r["path"]: (r["size"], r["mtime_ns"], r["scanner_version"]) for r in self.rows(
            "SELECT * FROM files WHERE dataset=? AND status IN ('ok','warning')", (dataset,))}

    def record_failure(self, run: int, path, stage: str, error: str, detail: str, attempts: int = 1) -> None:
        self.db.execute("INSERT INTO failures VALUES (?,?,?,?,?,?,?)",
                        (relative(path), stage, error, detail, attempts, run, now()))

    def record_file(self, run: int, dataset: str, path, record: dict, scanner_version: int,
                    attempts: int = 1) -> str:
        key, errors, warnings = relative(path), record["errors"], record["warnings"]
        status = "failed" if errors else "warning" if warnings else "ok"
        self.db.execute(
            "INSERT INTO versions SELECT path,sha256,revision,size,run_id,? FROM files "
            "WHERE path=? AND sha256 IS NOT NULL AND sha256 IS NOT ?", (run, key, record.get("sha256")))
        columns = ["path", "dataset", "pdb_id", "status", "errors", "warnings", "scanner_version", "run_id", *FIELDS]
        values = [key, dataset, record["pdb_id"], status, json.dumps(errors), json.dumps(warnings),
                  scanner_version, run, *(record.get(f) for f in FIELDS)]
        self.db.execute(f"INSERT OR REPLACE INTO files({','.join(columns)}) "
                        f"VALUES ({','.join('?' * len(columns))})", values)
        for code, detail in errors.items():
            self.record_failure(run, path, "scan", code, detail, attempts)
        return status

    def mark_missing(self, run: int, dataset: str, present: set[str]) -> int:
        gone = [r["path"] for r in self.rows(
            "SELECT path FROM files WHERE dataset=? AND status<>'missing'", (dataset,)) if r["path"] not in present]
        for path in gone:
            self.db.execute("UPDATE files SET status='missing', run_id=? WHERE path=?", (run, path))
            self.record_failure(run, PROJECT_ROOT / path, "scan", "missing", "file is no longer on disk")
        return len(gone)

    def record_parse(self, run: int, path: str, sha256: str, status: str, value=None, detail: str = "") -> None:
        value = value or {}
        self.db.execute("INSERT OR REPLACE INTO parses VALUES (?,?,?,?,?,?,?,?,?)",
                        (path, sha256, status, value.get("models"), value.get("chains"), value.get("atoms"),
                         detail, run, value.get("unnumbered_atoms", 0)))

    def entries(self, dataset: str | None = None, status=("ok", "warning"), atomistic=True) -> list[sqlite3.Row]:
        """Usable files, the lookup for downstream code. Coarse-grained models are left out by default."""
        marks = ",".join("?" * len(status))
        return self.rows(f"SELECT * FROM files WHERE status IN ({marks}) AND (? IS NULL OR dataset=?) "
                         f"AND atom_rows >= {int(atomistic)} "
                         "ORDER BY dataset, pdb_id", (*status, dataset, dataset))
