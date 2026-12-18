"""Build a publication-only SQLite registry from real bibliographic metadata.

No row identifiers, target descriptors, sequences, generated candidates, binding
values or training labels are imported. Explicit references and inferences have
different columns. A conflicting or missing reference never silently changes.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

from .collect import INPUTS, OUT, SNAP, projected

DATABASE = OUT / "publications.sqlite3"
RETRACTIONS = {"RetractionIn"}
CORRECTIONS = {"ErratumIn", "CorrectedandRepublishedIn", "CorrectedAndRepublishedIn"}
SCHEMA = """
CREATE TABLE provenance (name TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE publications (
  pmid TEXT PRIMARY KEY,
  year INTEGER,
  version TEXT,
  requested_by_pmid INTEGER NOT NULL CHECK(requested_by_pmid IN (0,1)),
  retracted INTEGER NOT NULL CHECK(retracted IN (0,1)),
  erratum INTEGER NOT NULL CHECK(erratum IN (0,1)),
  concern INTEGER NOT NULL CHECK(concern IN (0,1))
) WITHOUT ROWID;
CREATE TABLE article_dois (
  pmid TEXT NOT NULL REFERENCES publications, doi TEXT NOT NULL,
  PRIMARY KEY(pmid,doi)
) WITHOUT ROWID;
CREATE INDEX doi_search ON article_dois(doi);
CREATE TABLE article_types (
  pmid TEXT NOT NULL REFERENCES publications, category TEXT NOT NULL, PRIMARY KEY (pmid,category)
) WITHOUT ROWID;
CREATE TABLE notices (
  pmid TEXT NOT NULL REFERENCES publications, relation TEXT NOT NULL,
  notice_pmid TEXT, notice_doi TEXT
);
CREATE TABLE doi_checks (
  doi TEXT PRIMARY KEY, found_at_crossref INTEGER NOT NULL, year INTEGER, work_type TEXT
) WITHOUT ROWID;
CREATE TABLE citation_groups (
  source TEXT NOT NULL,
  claimed_pmid TEXT,
  doi_field TEXT,
  doi_in_citation TEXT,
  records INTEGER NOT NULL CHECK(records > 0),
  pmid_found INTEGER NOT NULL,
  title_matches_pmid INTEGER NOT NULL,
  title_supported_doi TEXT,
  field_conflict INTEGER NOT NULL,
  citation_conflict INTEGER NOT NULL,
  determination TEXT NOT NULL,
  linked_pmid TEXT REFERENCES publications,
  linked_doi TEXT
);
CREATE INDEX lookup_claim ON citation_groups(claimed_pmid);
CREATE INDEX lookup_decision ON citation_groups(determination);
CREATE VIEW source_counts AS
  SELECT source, sum(records) AS total_rows, count(distinct claimed_pmid) AS unique_claimed_pmids,
    sum(case when claimed_pmid is null then records else 0 end) AS absent_pmid_rows,
    sum(case when claimed_pmid is not null and pmid_found=0 then records else 0 end) AS missing_at_pubmed_rows,
    sum(records*field_conflict) AS doi_field_conflict_rows,
    sum(records*citation_conflict) AS citation_doi_conflict_rows,
    sum(case when linked_pmid is null then 0 else records end) AS linked_to_pubmed_rows
  FROM citation_groups GROUP BY source;
CREATE VIEW notice_counts AS
  SELECT c.source, n.pmid, n.relation, n.notice_pmid, n.notice_doi, sum(c.records) AS cited_rows
  FROM citation_groups c JOIN notices n ON c.claimed_pmid=n.pmid
  GROUP BY c.source,n.pmid,n.relation,n.notice_pmid,n.notice_doi;
CREATE VIEW source_notice_totals AS
  SELECT c.source,
    sum(coalesce(p.retracted,0)*c.records) AS retraction_rows,
    sum(coalesce(p.erratum,0)*c.records) AS erratum_rows,
    sum(coalesce(p.concern,0)*c.records) AS concern_rows,
    count(distinct case when p.retracted then p.pmid end) AS retracted_papers,
    count(distinct case when p.erratum then p.pmid end) AS papers_with_errata
  FROM citation_groups c LEFT JOIN publications p ON c.claimed_pmid=p.pmid
  GROUP BY c.source;
CREATE VIEW unresolved_references AS
  SELECT c.source,c.claimed_pmid,c.doi_field,c.doi_in_citation,c.title_supported_doi,
         a.pmid AS alternative_title_pmid,c.determination,c.records
  FROM citation_groups c LEFT JOIN article_dois a ON c.title_supported_doi=a.doi
  WHERE c.linked_pmid IS NULL;
CREATE VIEW identifier_issues AS
  SELECT * FROM citation_groups WHERE field_conflict OR citation_conflict
    OR determination IN ('review_conflicting_identifiers','review_ambiguous_title',
                        'unresolved_pmid','doi_title_only','missing_pmid_inferred','unresolved_identifier');
"""

# Publisher notice identifiers checked against the original records on 2026-12-13.
NOTICE_DOIS = {
    "26186737": "10.1371/journal.pbio.1002215",
    "32049982": "10.1371/journal.pone.0228838",
    "35768631": "10.1038/s41598-022-15433-x",
}


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def status(record):
    flags = {relation for relation, _ in record["links"]}
    retracted = bool(flags & RETRACTIONS or "Retracted Publication" in record["types"])
    correction = bool(flags & CORRECTIONS)
    concern = "ExpressionOfConcernIn" in flags
    return int(retracted), int(correction), int(concern)


def group_citations(rows, data):
    index = data["articles"]
    hashes = defaultdict(set)
    doi2pm = defaultdict(set)
    for key, article in index.items():
        for d in article["dois"]:
            doi2pm[d].add(key)
            hashes[d].update(article["citation_matches"])
    for d, record in data["crossref"].items():
        hashes[d].update(record.get("citation_matches", []))
    groups = Counter()
    for name, p, d, c, text in rows:
        h = sha256(text.encode()).hexdigest() if text else None
        current = index.get(p, {})
        official = set(current.get("dois", []))
        reported = {d, c} - {""}
        matched = h in current.get("citation_matches", [])
        support = {value for value in reported if h in hashes[value]}
        supported = next(iter(support)) if len(support) == 1 else None
        conflict_a = bool(d and official and d not in official)
        conflict_b = bool(c and official and c not in official)
        inferred_pmid = inferred_doi = None
        if p and p not in index:
            decision = "unresolved_pmid"
        elif len(support) > 1:
            decision = "review_ambiguous_title"
        elif p and matched and (not supported or supported in official or not official):
            # The complete normalized PubMed title agrees with the citation.
            inferred_pmid = p
            inferred_doi = next(iter(official)) if len(official) == 1 else supported
            decision = "pmid_title_with_conflict" if conflict_a or conflict_b else "pmid_title"
        elif p and (conflict_a or conflict_b or len(reported) > 1):
            # Two articles may be real. Retain both claims for review.
            decision = "review_conflicting_identifiers"
        elif p:
            inferred_pmid = p
            inferred_doi = next(iter(official)) if len(official) == 1 else None
            decision = "identifiers_only" if official & reported else "pmid_only"
        elif supported and len(reported) == 1:
            inferred_doi = supported
            if len(doi2pm[supported]) == 1:
                inferred_pmid = next(iter(doi2pm[supported]))
                decision = "missing_pmid_inferred"
            else:
                decision = "doi_title_only"
        elif len(reported) > 1:
            decision = "review_conflicting_identifiers"
        else:
            decision = "unresolved_identifier"
        group = (name, p or None, d or None, c or None, int(bool(current)),
                 int(matched), supported, int(conflict_a), int(conflict_b), decision,
                 inferred_pmid, inferred_doi)
        groups[group] += 1
    for group, count in groups.items():
        yield (*group[:4], count, *group[4:])


def populate(db):
    data = json.loads(SNAP.read_text(encoding="utf-8"))
    rows = list(projected())
    requested = {p for _, p, *_ in rows if p}
    if data["source_sha256"] != {k: v[-1] for k, v in INPUTS.items()}:
        raise ValueError("Source version mismatch")
    index = data["articles"]
    if (requested - index.keys() != set(data["not_found"]) or len(requested) != data["requested_count"]
            or set(data["dois_checked"]) != set(data["crossref"])):
        raise ValueError("Incomplete public citation snapshot")
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    manifest = {"fetched_utc": data["completed_utc"], "metadata_sha256": file_hash(SNAP),
                "pubmed": data["pubmed_endpoint"], "crossref": data["crossref_endpoint"],
                "builder_sha256": file_hash(Path(__file__)), "collector_sha256": file_hash(Path(__file__).with_name("collect.py")),
                "sqlite_version": sqlite3.sqlite_version, "python": sys.version.split()[0], **data["source_sha256"]}
    db.executemany("INSERT INTO provenance VALUES (?,?)", sorted(manifest.items()))
    for pmid, article in sorted(index.items()):
        db.execute("INSERT INTO publications VALUES(?,?,?,?,?,?,?)",
                   (pmid, article["year"], article["record_version"], int(pmid in requested), *status(article)))
        db.executemany("INSERT INTO article_dois VALUES(?,?)", ((pmid, d) for d in article["dois"]))
        db.executemany("INSERT INTO article_types VALUES(?,?)", ((pmid, t) for t in sorted(set(article["types"]))))
        for relation, notice in article["links"]:
            db.execute("INSERT INTO notices VALUES(?,?,?,?)",
                       (pmid, relation, notice or None, NOTICE_DOIS.get(notice)))
    for d, record in sorted(data["crossref"].items()):
        db.execute("INSERT INTO doi_checks VALUES(?,?,?,?)",
                   (d, int(record["found"]), record.get("year"), record.get("type")))
    db.executemany("INSERT INTO citation_groups VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   group_citations(rows, data))
    db.commit()
    totals = dict(db.execute("SELECT source,total_rows FROM source_counts"))
    if totals != Counter(r[0] for r in rows) or db.execute("PRAGMA foreign_key_check").fetchall():
        raise ValueError("Invalid cross-source counts or references")
    if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
        raise ValueError("Invalid SQLite file")


def check():
    origin = sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True)
    copy = sqlite3.connect(":memory:")
    try:
        populate(copy)
        if origin.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("Stored registry is damaged")
        query = "SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name"
        schema = copy.execute(query).fetchall()
        if schema != origin.execute(query).fetchall():
            raise ValueError("Registry schema differs")
        for kind, name, _ in schema:
            if kind not in ("table", "view"):
                continue
            statement = f'SELECT * FROM "{name}"'
            if Counter(origin.execute(statement)) != Counter(copy.execute(statement)):
                raise ValueError(f"Data differs in {name}")
        print("Verified every publication, source group, identifier and notice")
    finally:
        origin.close()
        copy.close()


def build():
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp) / DATABASE.name
        db = sqlite3.connect(dest)
        try:
            populate(db)
            print(db.execute("SELECT * FROM source_counts").fetchall())
            print(db.execute("SELECT determination,sum(records) FROM citation_groups GROUP BY determination").fetchall())
        finally:
            db.close()
        os.replace(dest, DATABASE)


if __name__ == "__main__":
    if sys.argv[1:] == ["--build"]:
        build()
    elif sys.argv[1:] == ["--verify"]:
        check()
    else:
        raise SystemExit("Use --build or --verify")
