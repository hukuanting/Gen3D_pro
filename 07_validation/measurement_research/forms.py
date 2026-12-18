"""Closed, snapshot-specific audit of how reported quantities were scalarised.

The allowlist for nonstandard text is tied to the exact CSV digest. Its only
purpose is to reconstruct aggregate discrepancies. Nothing writes row labels.
"""
from __future__ import annotations

import csv
import hashlib
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal as D
from typing import Optional

from .bibliography import UT, UT_SHA, doi, paper_id

FACTORS = {
    "M": D("1e9"), "mM": D("1e6"), "uM": D(1000), "nM": D(1), "pM": D(".001"),
    "nmol/mL": D(1000), "umol/L": D(1000), "nmol/L": D(1), "nmol/l": D(1),
}
NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
UNIT = "|".join(FACTORS)
POINT = re.compile(
    rf"(?i:(?:appar?ent |apperant )?kd(?:1| app)?)\s*[:=]?\s*[∼~]?\s*"
    rf"(?P<n>{NUMBER})\s*(?:\(?±\s*{NUMBER}\)?)?\s*"
    rf"(?:[×x]\s*10\^?(?P<e>-\d+))?\s*(?P<u>{UNIT})"
    rf"(?:\s*±\s*{NUMBER}\s*(?P<errunit>{UNIT})?)?[.;]?"
)
LIMIT = re.compile(rf"Kd:?\s*(?P<cmp>[<>]+)\s*({NUMBER})\s*({UNIT})")
INTERVAL = re.compile(rf"Kd:\s*(?:between )?({NUMBER})\s*(?:-|~|to|and)\s*({NUMBER})\s*({UNIT})")
EXP_INTERVAL = re.compile(r"Kd: 10-(\d+) to 10-(\d+) M")
UNCERTAIN = re.compile(rf"({NUMBER})\s*±\s*({NUMBER})\s*({UNIT})?")
MOLAR = re.compile(rf"({NUMBER})(?:\s*±\s*{NUMBER})?\s*({UNIT})\b")

# 1-based CSV record numbers after the header, never physical file lines.
# These forms were read in full. Restrict free-text exceptions to the pinned data.
CONTEXT = {
    14, 16, 17, 18, *range(77, 81), *range(82, 89), 102, 103, 112, 144, 145,
    202, 203, 205, 206, 350, 351, 352, 357, 369, 416, 625, 628, 663, 804, 805,
    814, 916, 1373, 1379, 1429,
}
METHODS = {*range(903, 907), 1266, 1391, 1397, 1447}
METHODS_NO_UNIT = {*range(1364, 1370)}
POOL = {*range(696, 707)}
ANNOTATED = {
    629, 664, 672, 673, 973, 974, *range(1082, 1090), 1317, 1378, 1380, 1390,
    1392, 1393, 1396, *range(1398, 1409), 1412, 1413, 1420, 1491,
}
WRONG_DIMENSION = {104, 108, 406, 407, 408, 1183, 1279}
AMBIGUOUS = {232, 775, 855, 1175}
MISSING_UNIT = {*range(19, 55), 419, 608, 613, *range(655, 659), 660, 661,
                *range(683, 688), 728, 953, 1004, 1161, 1177, *range(1200, 1205),
                1409, 1410, 1411, *range(1465, 1469), 1473, 1478, 1479}


@dataclass(frozen=True)
class Entry:
    pmid: str
    local_doi: str
    thrombin: str
    form: str
    number: Optional[D]
    values: tuple[D, ...] = ()
    unit: str = ""
    spread: tuple[D, ...] = ()
    approximate: bool = False


def standard(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(str.maketrans("μ−–—", "u---"))
    return " ".join(s.split())


def parse(position: int, row: dict[str, str]) -> Entry:
    target = row["Target "].strip().casefold()
    cohort = ""
    if "thrombin" in target:
        cohort = {"human": "human", "bovine": "bovine", "rat": "rat",
                  "human and porcine": "mixed"}[target.rsplit(", ", 1)[1]]
    raw = row["Kd (nM)"].strip()
    kd = None if raw in ("", "TBD") else D(raw)
    if kd is not None and (not kd.is_finite() or kd <= 0):
        raise ValueError("Nonpositive or invalid scalar")
    a = standard(row["Affinity"])

    def entry(form: str, values=(), unit="", spread=()) -> Entry:
        return Entry(paper_id(row), doi(row["Journal DOI"]), cohort, form, kd, tuple(values),
                     unit, tuple(spread), bool(re.search(r"[∼~]", a)))

    if a.lower() in {"not reported", "no reported", "not applicable", "tbd"}:
        return entry("no_estimate")
    if position in WRONG_DIMENSION:
        return entry("dimension_incompatible")
    if position in MISSING_UNIT:
        return entry("missing_unit")
    if position in AMBIGUOUS:
        return entry("ambiguous_notation")
    if position in POOL:
        if "pool" not in a.lower():
            raise ValueError("Pool annotation changed")
        return entry("pooled_values", [D(n) * FACTORS[u] for n, u in MOLAR.findall(a)])
    if position in METHODS | METHODS_NO_UNIT:
        field = a.split("IC50", 1)[0]
        pairs = UNCERTAIN.findall(field)
        if position == 1397:  # The second centre has no reported +/- value.
            return entry("two_methods", [D(n) * FACTORS[u] for n, u in MOLAR.findall(field)])
        if len(pairs) != 2:
            raise ValueError("Not a pair of reported values")
        if position in METHODS_NO_UNIT:
            if any(u for _, _, u in pairs):
                raise ValueError("Unit appeared in expected unitless pair")
            return entry("two_methods_unit_absent", [D(n) for n, _, _ in pairs],
                         spread=[D(s) for _, s, _ in pairs])
        return entry("two_methods", [D(n) * FACTORS[u] for n, _, u in pairs],
                     spread=[D(s) * FACTORS[u] for _, s, u in pairs])
    if position in CONTEXT:
        # Additional concentrations in these two records describe the medium.
        pairs = MOLAR.findall(a)
        if position in (112, 814):
            pairs = [(n, u) for n, u in pairs if u in {"nM", "uM"}]
        values = [D(n) * FACTORS[u] for n, u in pairs]
        if len(values) != 2:
            raise ValueError(f"Review paired values in source record {position}")
        return entry("two_contexts_or_components", values)
    if position == 1394:
        return entry("mixed_computational_experimental")
    if position in {*range(835, 841), 1492, 820}:
        return entry("qualitative")
    if position in {208, 209, 210, 211, 213, 214}:
        return entry("biphasic_single_component")
    if position == 1055:
        return entry("labelled_ka")
    limit = LIMIT.fullmatch(a)
    if limit:
        category = "upper_bound" if "<" in limit["cmp"] else "lower_bound"
        return entry(category, (D(limit[2]) * FACTORS[limit[3]],))
    rng = INTERVAL.fullmatch(a.replace("1,000", "1000"))
    if rng:
        return entry("interval", (D(rng[1]) * FACTORS[rng[3]], D(rng[2]) * FACTORS[rng[3]]))
    expo = EXP_INTERVAL.fullmatch(a)
    if expo:
        return entry("interval", [D(10) ** (9 - int(exp)) for exp in expo.groups()])
    # A second endpoint (Ki or IC50) is never converted to Kd.
    if position in (264, 265):
        a = a.split("; ")[1]
    if not re.match(r"(?i)(?:kd|apparent kd|apperant kd)", a):
        return entry("other_endpoint")
    value = re.split(r"\s*[,;&]?\s*(?:Ki:|IC50\s*[:=]|inhibition constant)", a, 1)[0].strip()
    m = POINT.match(value) if position in ANNOTATED else POINT.fullmatch(value)
    if not m or (m["errunit"] and m["errunit"] != m["u"]):
        raise ValueError(f"Unchecked syntax in source record {position}")
    scalar = D(m["n"]) * D(10) ** int(m["e"] or 0) * FACTORS[m["u"]]
    if scalar <= 0:
        raise ValueError("Unexpected centre")
    return entry("single", [scalar], m["u"])


def source_rows() -> list[Entry]:
    if hashlib.sha256(UT.read_bytes()).hexdigest() != UT_SHA:
        raise ValueError("Snapshot changed. Re-adjudicate free text before analysis.")
    with UT.open(encoding="utf-8-sig", newline="") as stream:
        return [parse(i, row) for i, row in enumerate(csv.DictReader(stream), 1)]
