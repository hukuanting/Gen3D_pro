"""Validate all public citation inputs, registry rows and the byte inventory offline."""
from collections import Counter
from contextlib import closing
import csv
from hashlib import sha256
import json
import sqlite3

from scripts.literature_sources import archive_integrity as archive
from scripts.literature_sources import collect, registry


def open_readonly(file):
    return sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)


def test_original_files_and_complete_registry():
    totals = {}
    for src, (filename, _, checksum) in collect.INPUTS.items():
        file = collect.RAW / filename
        assert sha256(file.read_bytes()).hexdigest() == checksum
        with file.open(encoding="cp1252" if src == "aptadb" else "utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            width = len(next(reader))
            shapes = Counter(len(row) for row in reader)
            assert set(shapes) == {width}
            totals[src] = shapes[width]
    with closing(open_readonly(registry.DATABASE)) as db:
        assert totals == dict(db.execute("SELECT source,total_rows FROM source_counts"))
        assert db.execute("SELECT sum(records) FROM citation_groups").fetchone()[0] == sum(totals.values()) == 18904
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    registry.check()


def test_all_ids_accounted_for_without_inference_by_similarity():
    source = json.loads(collect.SNAP.read_text(encoding="utf-8"))
    claimed = Counter(p for _, p, *_ in collect.projected() if p)
    fetched = set(source["articles"])
    missed = set(source["not_found"])
    assert len(claimed) == 989
    assert set(claimed) - fetched == missed
    assert sum(claimed[p] for p in missed) == 4
    assert len(fetched - set(claimed)) == 5
    assert set(source["dois_checked"]) == set(source["crossref"])
    with closing(open_readonly(registry.DATABASE)) as db:
        assert db.execute("SELECT count(*) FROM publications").fetchone()[0] == len(fetched)
        assert dict(db.execute("SELECT claimed_pmid,sum(records) FROM citation_groups "
                               "WHERE claimed_pmid IS NOT NULL GROUP BY claimed_pmid")) == claimed
        assert db.execute("SELECT sum(records) FROM citation_groups WHERE linked_pmid IS NOT NULL").fetchone()[0] == 16556
        assert db.execute("SELECT sum(records) FROM unresolved_references").fetchone()[0] == 2348
        assert db.execute("SELECT sum(records) FROM citation_groups WHERE determination='review_conflicting_identifiers' "
                          "AND linked_pmid IS NULL AND linked_doi IS NULL").fetchone()[0] == 10
        assert db.execute("SELECT sum(records) FROM citation_groups WHERE claimed_pmid IS NULL "
                          "AND linked_pmid IS NOT NULL AND title_supported_doi=linked_doi").fetchone()[0] == 1


def test_notices_against_all_indexed_records():
    data = json.loads(collect.SNAP.read_text(encoding="utf-8"))
    affected = {p for p, item in data["articles"].items() if "Retracted Publication" in item["types"]}
    links = [(p, typ, other or None) for p, item in data["articles"].items() for typ, other in item["links"]]
    assert affected == {p for p, typ, _ in links if typ == "RetractionIn"}
    assert len(affected) == 3
    with closing(open_readonly(registry.DATABASE)) as db:
        assert set(x[0] for x in db.execute("SELECT pmid FROM publications WHERE retracted=1")) == affected
        assert Counter(db.execute("SELECT pmid,relation,notice_pmid FROM notices")) == Counter(links)
        assert db.execute("SELECT count(*) FROM notices WHERE relation='RetractionIn' "
                          "AND notice_doi IS NOT NULL").fetchone()[0] == 3
        assert db.execute("SELECT count(distinct pmid) FROM notices WHERE relation='ErratumIn'").fetchone()[0] == 13
        assert db.execute("SELECT sum(retraction_rows),sum(erratum_rows) FROM source_notice_totals").fetchone() == (85, 176)
        assert db.execute("SELECT sum(records) FROM citation_groups WHERE claimed_pmid IN "
                          "(SELECT pmid FROM publications WHERE retracted=1)").fetchone()[0] == 85


def test_registry_contains_only_public_metadata():
    raw = json.loads(collect.SNAP.read_text(encoding="utf-8"))
    for item in raw["articles"].values():
        assert set(item) == {"dois", "links", "citation_matches", "types", "year", "record_version"}
        assert all(len(key) == 64 for key in item["citation_matches"])
    with closing(open_readonly(registry.DATABASE)) as db:
        fields = {x[0] for x in db.execute("SELECT p.name FROM sqlite_master m, pragma_table_info(m.name) p "
                                          "WHERE m.type='table'")}
        assert not fields & {"sequence", "target", "abstract", "title", "authors", "email", "conditions", "kd"}


def test_every_file_and_duplicate_group_is_accounted_for():
    sizes = {sha256(f.relative_to(archive.ROOT).as_posix().encode()).hexdigest(): f.stat().st_size
             for f in archive.paths()}
    with closing(open_readonly(archive.LEDGER)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert dict(db.execute("SELECT path_sha256,bytes FROM files")) == sizes
        assert db.execute("SELECT count(*) FROM files WHERE length(sha256)<>64 OR bytes=0").fetchone()[0] == 0
        hashes = Counter(d[0] for d in db.execute("SELECT sha256 FROM files"))
        duplicate_counts = {k: v for k, v in hashes.items() if v > 1}
        assert duplicate_counts == dict(db.execute("SELECT sha256,copies FROM duplicates"))
        assert sum(n - 1 for n in duplicate_counts.values()) == len(sizes) - len(hashes)
        assert sum(sizes.values()) == 17983435840
