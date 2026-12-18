"""Census of every primary file in the project's raw literature folder."""
from __future__ import annotations

import csv
import hashlib
from collections import Counter
from decimal import Decimal as D
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from .bibliography import RAW, UT
from .forms import FACTORS, standard
from .published import span


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def workbook(path: Path) -> dict:
    # Only header strings and the count of nonempty records are required.
    with ZipFile(path) as archive:
        sheets = [x for x in archive.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+.xml", x)]
        if len(sheets) != 1:
            raise ValueError("Spreadsheet format changed")
        rows = ET.fromstring(archive.read(sheets[0])).findall(".//{*}row")
        cells = [int(c.find("{*}v").text) for c in rows[0] if c.get("t") == "s"]
        strings = ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("{*}si")
        names = ["".join(strings[k].itertext()).strip().lower() for k in cells]
        if len(names) != 7 or any("kd" in n or "affinity" in n for n in names):
            raise ValueError("Unexpected spreadsheet headers")
        return {"rows": sum(r.find(".//{*}v") is not None for r in rows[1:]),
                "columns": len(names), "role": "cross_reference_no_affinity_column"}


def aptadb_notes(records: list[dict]) -> dict:
    # Lexical inventory only. The same field can contain assay inputs and readouts.
    # The replacement corrects a recurring legacy encoding in this snapshot only.
    result = {}
    words = re.compile(r"\b(?:k[_ ]?d|dissociation constant|affinity)\b", re.I)
    concentration = re.compile(r"\d\s*(?:[a-z]?m(?:ol)?\b|[pnum]mol/|[x×]\s*10)", re.I)
    hits = set()
    for column in ["Assay", "Applications", "Function", "Aptamer description"]:
        strings = [standard(r[column]).replace("¦Ì", "u") for r in records]
        found = [i for i, s in enumerate(strings) if words.search(s) and concentration.search(s)]
        hits.update(found)
        result[column] = {"both_markers": len(found),
                          "distinct_texts": len(set(strings[i] for i in found))}
    return {"columns": result, "rows_with_both_markers": len(hits)}


def csv_file(path: Path) -> dict:
    enc = "cp1252" if path.name.startswith("aptadb_") else "utf-8-sig"
    with path.open(encoding=enc, newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        if not headers or len(set(headers)) != len(headers):
            raise ValueError(f"Invalid header in {path.name}")
        fields = {"Kd", "Target", "Assay", "Applications", "Aptamer description", "Function", "outcome"}
        records = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Unexpected column count in {path.name}")
            records.append({k: v for k, v in row.items() if k in fields})
    summary = {"rows": len(records), "columns": len(headers), "encoding": enc}
    if path == UT:
        summary["role"] = "paired_fields"
    elif path.name == "aptagen_with_uniprot_and_pdb.csv":
        summary["role"] = "single_field"
        vals, units = [], Counter()
        for r in records:
            val = standard(r["Kd"])
            if val:
                match = re.fullmatch(r"(\d+(?:\.\d+)?)\s+(pM|nM|uM)", val)
                if not match or D(match[1]) <= 0:
                    raise ValueError("Unexpected AptaGen numeric format")
                vals.append(D(match[1]) * FACTORS[match[2]])
                units[match[2]] += 1
        focus = [r for r in records if re.search(r"(?i)(?<![a-z])thrombin(?![a-z])", r["Target"])]
        summary.update({"numeric": len(vals), "units": dict(units), "reported_nm": span(vals),
                        "thrombin_label": len(focus),
                        "thrombin_numeric": sum(bool(r["Kd"].strip()) for r in focus)})
    else:
        if any("kd" == k.strip().lower() or "dissociation constant" in k.lower() for k in headers):
            raise ValueError("New structured quantitative endpoint")
        summary["role"] = "no_dedicated_kd_column"
        if path.name == "aptadb_aptamer.csv":
            summary["narrative"] = aptadb_notes(records)
        if path.name == "aptamerbase_experiments.csv":
            outcomes = [r["outcome"].strip() for r in records]
            summary["outcome"] = dict(Counter(
                "empty" if not s else "url" if s.startswith(("http://", "https://")) else "other"
                for s in outcomes
            ))
    return summary


def inventory() -> dict:
    result = {}
    for path in sorted(RAW.iterdir(), key=lambda x: x.name.lower()):
        if path.is_dir():
            raise ValueError("Unexpected nested raw source")
        if path.suffix == ".xlsx":
            detail = workbook(path)
        elif path.suffix == ".csv":
            detail = csv_file(path)
        else:
            raise ValueError(f"Unreviewed source type: {path.suffix}")
        result[path.name] = {"sha256": sha(path), **detail}
    return result
