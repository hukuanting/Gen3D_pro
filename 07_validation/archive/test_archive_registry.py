import gzip
import os

import pytest

from conftest import mmcif
from scripts.archive.batch import parse, run_batch, scan
from scripts.archive.registry import Registry
from scripts.archive.report import write_report


def _work(kind, marker):
    """Worker used by the batch tests; must be importable by child processes."""
    if kind == "crash":
        os._exit(3)
    if kind == "flaky" and not marker.exists():
        marker.touch()
        raise PermissionError("file is in use")
    if kind == "bad":
        raise ValueError("bad content")
    return kind


def test_batch_retries_and_isolates_crashes(tmp_path):
    items = [(kind, tmp_path / f"{i}") for i, kind in enumerate(["ok"] * 12 + ["flaky", "bad", "crash"] + ["ok"] * 12)]
    results = list(run_batch(_work, items, workers=2, retries=2, backoff=0.01))
    assert sorted(r.item[1] for r in results) == sorted(i[1] for i in items)
    by_kind = {r.item[0]: r for r in results if r.item[0] != "ok"}
    assert by_kind["flaky"].value == "flaky"
    assert (by_kind["bad"].error, by_kind["bad"].attempts) == ("ValueError", 1)
    assert by_kind["crash"].error == "WorkerCrashed"
    assert all(r.value == "ok" for r in results if r.item[0] == "ok")


def test_scan_is_incremental_and_resumable(archive):
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for d in archive.datasets.values() for p in d.path.iterdir()}
    assert scan(archive, ["dna"], limit=2, quiet=True)["dna"]["ok"] == 2
    second = scan(archive, list(archive.datasets), quiet=True)
    assert second["dna"]["unchanged"] == 2 and second["dna"]["ok"] == 1
    third = scan(archive, list(archive.datasets), quiet=True)
    assert {name: d["unchanged"] for name, d in third.items()} == {"legacy": 1, "dna": 3, "rna": 1}
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before}
    with Registry(archive.registry, readonly=True) as registry:
        assert len(registry.entries()) == 5 and len(registry.entries("dna")) == 3
        hashes = registry.rows("SELECT content_sha256 FROM files WHERE pdb_id='1ABC'")
        assert len(hashes) == 2 and hashes[0][0] == hashes[1][0]


def test_failures_versions_and_recovery_stay_traceable(archive):
    path = archive.dataset("dna").path / "2ABC.cif.gz"
    good = path.read_bytes()
    path.write_bytes(good[:-20])
    assert scan(archive, ["dna"], quiet=True)["dna"]["failed"] == 1
    assert not write_report(archive, ["dna"])[0]
    path.write_bytes(good)
    assert scan(archive, ["dna"], quiet=True)["dna"] == {
        "files": 3, "unchanged": 2, "inventory_mismatch": 0, "newly_missing": 0, "ok": 1}
    assert write_report(archive, ["dna"])[0]
    path.unlink()
    assert scan(archive, ["dna"], quiet=True)["dna"]["newly_missing"] == 1
    assert not write_report(archive, ["dna"])[0]
    with Registry(archive.registry, readonly=True) as registry:
        assert [r["error"] for r in registry.rows("SELECT error FROM failures ORDER BY rowid")] == ["corrupt_gzip", "missing"]
        assert len(registry.rows("SELECT * FROM versions")) == 1


def test_inventory_is_compared_with_the_download_manifest(archive):
    folder = archive.dataset("dna").path
    (folder / "ids.txt").write_text("1ABC\n2ABC\n9ABC\n")
    size = (folder / "1ABC.cif.gz").stat().st_size
    (folder / "manifest.csv").write_text(f"pdb_id,status,bytes\n1ABC,ok,{size}\n2ABC,ok,1\n3ABC,ok,{size}\n")
    assert scan(archive, ["dna"], quiet=True)["dna"]["inventory_mismatch"] == 3
    assert not write_report(archive, ["dna"])[0]


def test_full_parse_is_recorded_once(archive):
    scan(archive, ["dna"], quiet=True)
    assert parse(archive, ["dna"], sample=0, quiet=True)["dna"] == {"selected": 3, "ok": 3}
    assert parse(archive, ["dna"], sample=0, quiet=True)["dna"] == {"selected": 3, "unchanged": 3}
    with Registry(archive.registry, readonly=True) as registry:
        assert [tuple(r) for r in registry.rows("SELECT DISTINCT models,chains,atoms FROM parses")] == [(1, 2, 5)]


def test_readonly_registry_cannot_write(archive):
    scan(archive, ["rna"], quiet=True)
    with Registry(archive.registry, readonly=True) as registry, pytest.raises(Exception, match="readonly"):
        registry.start_run("x", {})
