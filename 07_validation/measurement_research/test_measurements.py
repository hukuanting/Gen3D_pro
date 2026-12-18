"""Full-snapshot integration checks on reported experimental measurements."""
from collections import Counter
from decimal import Decimal
import csv
import json
import re
import statistics

from . import bibliography as bib
from . import study


def test_all_pmids_and_dual_source_rows():
    with bib.UT.open(encoding="utf-8-sig", newline="") as handle:
        raw = list(csv.DictReader(handle))
    assert len(raw) == 1495
    snapshot = json.loads(bib.SNAPSHOT.read_text(encoding="utf-8"))
    assert set(bib.load_public_ids()) == set(snapshot["dois_by_pmid"])
    assert len(snapshot["dois_by_pmid"]) == 502
    assert snapshot["dois_by_pmid"]["32222697"] == ["10.1016/j.isci.2020.100979"]
    assert len([r for r in raw if "thrombin" in r["Target "].casefold()]) == 34
    assert sum(1 for r in raw if re.fullmatch(r"\d+(\.\d+)?", r["Kd (nM)"].strip())) == 1112


def test_real_range_documented_as_midpoint():
    data = study.source_rows()
    group = [r for r in data if r.pmid == "1741036" and r.thrombin]
    assert len(group) == 2
    assert all(r.form == "interval" and r.values == (25, 200) for r in group)
    assert all(r.number == statistics.mean(r.values) for r in group)


def test_crosschecks_entire_human_subset():
    job = study.analyze()
    group = job["thrombin"]
    assert group["human_only"]["all_rows"] == 30
    assert group["human_only"]["numeric"] == 24
    assert group["human_only"]["single"] == 22
    assert group["human_only"]["matched_central_estimates"] == 8
    assert len(group["papers"]) == 9
    assert sum(x["rows"] for x in group["papers"]) == 34
    for item in group["papers"]:
        assert sum(item["forms"].values()) == item["rows"]


def test_all_original_units():
    # Independent multiplication of literal database fields for simple forms.
    with bib.UT.open(encoding="utf-8-sig", newline="") as handle:
        raw = list(csv.DictReader(handle))
    checked = Counter()
    for cell, record in zip(raw, study.source_rows(), strict=True):
        m = re.fullmatch(r"Kd: (\d+(?:\.\d+)?) (pM|nM|µM|μM|uM|mM|M)", cell["Affinity"].strip())
        if not m:
            continue
        multiplier = {"pM": "0.001", "nM": "1", "µM": "1000", "μM": "1000",
                      "uM": "1000", "mM": "1000000", "M": "1000000000"}[m[2]]
        assert record.values == (Decimal(m[1]) * Decimal(multiplier),)
        checked[m[2]] += 1
    assert sum(checked.values()) > 100
    assert len(checked) >= 3


def test_published_tables_vs_primary_pairs():
    report = study.analyze()
    panel = report["published"]["cell_rna"]
    assert panel["cells"] == {"quantified": 13, "not_detected": 17, "not_determined": 2}
    assert panel["target_pairs"]["n"] == 6
    assert panel["matched_centres"] == 12
    assert panel["matched_plus_minus"] == 11
    assert panel["target_positive_with_quantified_control"] == 1
    assert report["published"]["nanobody"]["pairs"]["n"] == 3
    assert report["published"]["thrombin_readout"]["paired"]["n"] == 2
    assert report["published"]["thrombin_rna"]["censored_related_controls"] == 6


def test_outputs_are_reproducible_aggregates():
    expected = json.loads((bib.HERE / "results.json").read_text(encoding="utf-8"))
    assert study.analyze() == expected
    raw = json.dumps(expected)
    assert not re.search(r"[ACGTU]{10,}|@|[A-Za-z]:\\\\", raw)
    assert "Aptamer Sequence" not in raw
    assert len(expected["inputs"]) == 7
    assert sum(expected["utexas"]["forms"].values()) == 1495
    assert sum(expected["utexas"]["numeric_forms"].values()) == 1112
