"""Acquire a minimal, public PMID-to-DOI snapshot. No sequences or abstracts.

Only a deliberate direct invocation makes requests. Analysis is fully offline.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "01_raw_data" / "finetune" / "raw"
UT = RAW / "utexas_aptamers.csv"
UT_SHA = "2545d2582fadc174c8382cc426108c69036eb48a6fcec22c470df0c0e4979f9b"
SNAPSHOT = HERE / "public_dois.json"
ENDPOINT = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


def paper_id(row: dict[str, str]) -> str:
    address = row["Link to PubMed Entry"].strip()
    match = re.match(r"https?://pubmed\.ncbi\.nlm\.nih\.gov\.?/(\d{5,9})(?:/|$)", address)
    if not match:
        match = re.search(r"\bPMID:\s*(\d{5,9})\b", row["Journal DOI"])
    return match[1] if match else ""


def doi(raw: str) -> str:
    match = re.search(r"\b10\.\d{4,9}/[^\s?#]+", unquote(raw.strip()).lower())
    return match[0].rstrip(".") if match else ""


def load_public_ids() -> list[str]:
    if hashlib.sha256(UT.read_bytes()).hexdigest() != UT_SHA:
        raise ValueError("Unexpected input snapshot")
    with UT.open(encoding="utf-8-sig", newline="") as stream:
        return sorted({val for row in csv.DictReader(stream) if (val := paper_id(row))})


def collect() -> None:
    import requests

    ids = load_public_ids()
    snapshot: dict[str, list[str]] = {}
    with requests.Session() as client:
        for first in range(0, len(ids), 80):
            batch = ids[first:first + 80]
            for attempt in range(4):
                try:
                    response = client.get(
                        ENDPOINT, timeout=30,
                        params={"db": "pubmed", "id": ",".join(batch), "retmode": "json"},
                    )
                    response.raise_for_status()
                    data = response.json()["result"]
                    if set(batch) != set(data["uids"]):
                        raise ValueError("Incomplete ESummary response")
                    for pmid in batch:
                        if data[pmid]["uid"] != pmid:
                            raise ValueError("Unexpected ESummary record")
                        values = {doi(v["value"]) for v in data[pmid]["articleids"]
                                  if v["idtype"] == "doi"}
                        if "" in values:
                            raise ValueError("Unexpected DOI field")
                        snapshot[pmid] = sorted(values)
                    break
                except (KeyError, ValueError, requests.RequestException) as exc:
                    if attempt == 3:
                        raise RuntimeError(f"Batch {first // 80 + 1} failed: {type(exc).__name__}") from None
                    time.sleep(2 ** attempt)
            print(f"Public bibliographic records retrieved: {len(snapshot)} / {len(ids)}", flush=True)
            time.sleep(0.45)
    if sorted(snapshot) != ids:
        raise ValueError("Partial snapshot refused")
    payload = {"endpoint": ENDPOINT, "db": "pubmed", "source_sha256": UT_SHA,
               "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "dois_by_pmid": snapshot}
    SNAPSHOT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    collect()
