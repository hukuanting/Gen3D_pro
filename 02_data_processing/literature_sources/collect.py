"""Collect public citation metadata and correction links. No biomolecule table is produced.

Run with --fetch to refresh the dated snapshot. Registry construction works offline.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
import sys
import time
import unicodedata
from urllib.parse import quote, unquote
import xml.etree.ElementTree as ET

BASE = Path(__file__).resolve().parents[2] / "01_raw_data"
RAW = BASE / "finetune" / "raw"
OUT = BASE / "bibliography"
SNAP = OUT / "citation_metadata.json"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
CROSSREF = "https://api.crossref.org/works/"
INPUTS = {
    "utexas": ("utexas_aptamers.csv", "", "2545d2582fadc174c8382cc426108c69036eb48a6fcec22c470df0c0e4979f9b"),
    "aptadb": ("aptadb_interaction.csv", "Reference(pubmed ID)", "6dbd97f20fa6f98d359d697713c43032d5a6a3c1a400d80ef28a150d676dff86"),
    "aptamerbase": ("aptamerbase_experiments.csv", "pubmed", "2f6bd5dbfa9736e4066000e24af72a8d7823e6b82886ac25186459942f334853"),
}


def norm(s):
    text = unescape(unicodedata.normalize("NFKC", str(s)))
    return "".join(c for c in text.casefold() if c.isalnum())


def doi(s):
    match = re.search(r"\b10\.\d{4,9}/[^\s?#]+", unquote(s).lower())
    if not match:
        return ""
    value = match[0].rstrip(".,")
    while value.endswith(")") and value.count(")") > value.count("("):
        value = value[:-1]
    return value


def projected():
    """Minimise retained fields before any remote requests."""
    for source, (name, field, digest) in INPUTS.items():
        file = RAW / name
        if sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError("Unknown citation dump")
        with file.open(encoding="cp1252" if source == "aptadb" else "utf-8-sig", newline="") as handle:
            for r in csv.DictReader(handle):
                if field:
                    pmid, a, b, citation = r[field].strip(), "", "", ""
                else:
                    m = re.search(r"pubmed\.ncbi\.nlm\.nih\.gov\.?/(\d+)", r["Link to PubMed Entry"])
                    m = m or re.search(r"\bPMID:\s*(\d+)", r["Journal DOI"])
                    pmid = m[1] if m else ""
                    a, b = doi(r["Journal DOI"]), doi(r["Citation"])
                    citation = norm(r["Citation"])
                if pmid and not re.fullmatch("[0-9]{5,9}", pmid):
                    raise ValueError("Unexpected PMID syntax")
                yield source, pmid, a, b, citation


def time_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get(client, url, params, optional=False):
    import requests
    for attempt in range(4):
        time.sleep(0.42 + (2 ** attempt if attempt else 0))
        try:
            response = client.get(url, params=params, timeout=(10, 55))
            if response.status_code in (400, 404) and optional:
                return None
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            if attempt == 3:
                raise RuntimeError(f"Metadata request failed: {type(exc).__name__}") from None


def title_matches(title, candidates):
    # A complete article title, not a fuzzy token threshold.
    t = norm(title)
    return sorted(key for key, value in candidates.items() if len(t) >= 20 and t in value)


def extract(node, candidates):
    med = node.find("MedlineCitation")
    pmid = med.findtext("PMID")
    article = med.find("Article")
    title = article.find("ArticleTitle")
    title = "".join(title.itertext()) if title is not None else ""
    info = article.find("Journal/JournalIssue/PubDate")
    year = re.search(r"\b(?:19|20)\d{2}\b", " ".join(info.itertext())) if info is not None else None
    ids = node.findall("PubmedData/ArticleIdList/ArticleId[@IdType='doi']")
    ids += [x for x in article.findall("ELocationID[@EIdType='doi']") if x.get("ValidYN") != "N"]
    dois = {doi(x.text or "") for x in ids} - {""}
    related = []
    for link in med.findall("CommentsCorrectionsList/CommentsCorrections"):
        relation, key = link.get("RefType"), link.findtext("PMID", "")
        related.append([relation, key])
    return pmid, {
        "dois": sorted(dois), "year": int(year[0]) if year else None,
        "types": sorted(t.text for t in article.findall("PublicationTypeList/PublicationType") if t.text),
        "links": sorted(related), "citation_matches": title_matches(title, candidates),
        "record_version": med.find("PMID").get("Version"),
    }


def fetch_ids(client, ids, candidates):
    result = {}
    wanted = sorted(set(ids), key=int)
    for first in range(0, len(wanted), 48):
        batch = wanted[first:first + 48]
        resp = get(client, EUTILS + "efetch.fcgi",
                   {"db": "pubmed", "retmode": "xml", "id": ",".join(batch)})
        root = ET.fromstring(resp.content)
        if root.tag != "PubmedArticleSet":
            raise ValueError("No valid PubMed XML response")
        for entry in root.findall("PubmedArticle"):
            key, record = extract(entry, candidates)
            if key not in batch or key in result:
                raise ValueError("Unexpected PubMed join")
            result[key] = record
        print(f"PubMed retrieval progress: {first + len(batch)}/{len(wanted)}", flush=True)
    return result


def resolve_dois(client, ids):
    result = set()
    for i in range(0, len(ids), 8):
        term = " OR ".join(f'"{d}"[doi]' for d in ids[i:i+8])
        s = get(client, EUTILS + "esearch.fcgi",
                {"db": "pubmed", "retmode": "json", "term": term, "retmax": 200}).json()["esearchresult"]
        if int(s["count"]) != len(s["idlist"]) or len(s["idlist"]) > 64:
            raise ValueError("DOI search result unexpectedly broad")
        result.update(s["idlist"])
    return result


def crossref(client, key, candidates):
    r = get(client, CROSSREF + quote(key, safe="/"), {}, optional=True)
    if r is None:
        return {"found": False}
    m = r.json()["message"]
    if doi(m["DOI"]) != key:
        raise ValueError("Unexpected Crossref DOI")
    return {"found": True, "type": m.get("type"), "year": m.get("issued", {}).get("date-parts", [[None]])[0][0],
            "citation_matches": title_matches((m.get("title") or [""])[0], candidates),
            "updates": [[e.get("type"), doi(e.get("DOI") or "")] for e in m.get("update-to", [])]}


def save(data, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def fetch():
    import requests
    rows = list(projected())
    requested = {p for _, p, _, _, _ in rows if p}
    local = {sha256(t.encode()).hexdigest(): t for *_, t in rows if t}
    started = time_utc()
    with requests.Session() as client:
        articles = fetch_ids(client, requested, local)
        missing = sorted(requested - articles.keys())
        for key in missing:
            resp = get(client, EUTILS + "esearch.fcgi",
                       {"db": "pubmed", "retmode": "json", "term": f"{key}[uid]"})
            if key in resp.json()["esearchresult"]["idlist"]:
                raise ValueError("PMID exists but is missing from EFetch")
        payload = {"started_utc": started, "pubmed_endpoint": EUTILS, "crossref_endpoint": CROSSREF,
                   "requested_count": len(requested), "not_found": missing, "articles": articles,
                   "source_sha256": {key: v[-1] for key, v in INPUTS.items()}, "requests": requests.__version__}
        checkpoint = OUT / "citation_metadata.partial.json"
        save(payload, checkpoint)
        unmatched = sorted({d for _, p, a, b, _ in rows for d in (a, b)
                            if d and d not in articles.get(p, {}).get("dois", [])})
        if any(not re.fullmatch(r"10\.\d{4,9}/[a-z0-9_./()\-]+", d) for d in unmatched):
            raise ValueError("Unexpected public DOI syntax")
        alternatives = resolve_dois(client, unmatched) - requested
        extra = fetch_ids(client, alternatives, local)
        articles.update({k: v for k, v in extra.items() if set(v["dois"]) & set(unmatched)})
        payload["dois_checked"] = unmatched
        payload["crossref"] = {}
        for i, key in enumerate(unmatched, 1):
            payload["crossref"][key] = crossref(client, key, local)
            print("Crossref", i, "/", len(unmatched), flush=True)
            save(payload, checkpoint)
    payload["completed_utc"] = time_utc()
    save(payload, SNAP)
    checkpoint.unlink(missing_ok=True)
    print("Public identifiers:", len(requested), "not found:", len(missing),
          "additional records confirmed by DOI:", len(articles) + len(missing) - len(requested))


if __name__ == "__main__":
    if sys.argv[1:] != ["--fetch"]:
        raise SystemExit("Use --fetch to request public metadata")
    fetch()
