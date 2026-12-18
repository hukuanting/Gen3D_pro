r"""Offline, aggregate-only reanalysis. Run from the root with
.venv\Scripts\python.exe -m scripts.measurement_research.study
"""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal as D
import json
import platform
from statistics import median
import sys

from .bibliography import HERE, SNAPSHOT, UT_SHA, load_public_ids
from .forms import Entry, FACTORS, source_rows
from .inventory import inventory, sha
from .published import conflicts, paired, published, read_notes, six, span, thrombin


def references(rows: list[Entry], snapshot: dict) -> dict:
    lookup = snapshot["dois_by_pmid"]
    if snapshot["source_sha256"] != UT_SHA or sorted(lookup) != load_public_ids():
        raise ValueError("PMID snapshot is not complete")
    status = Counter()
    conflicts_by_id = Counter()
    for r in rows:
        if not r.pmid:
            status["no_explicit_pmid"] += 1
        elif not r.local_doi:
            status["no_local_doi"] += 1
        elif not lookup[r.pmid]:
            status["no_pubmed_doi"] += 1
        elif r.local_doi in lookup[r.pmid]:
            status["agrees"] += 1
        else:
            status["conflicts"] += 1
            conflicts_by_id[r.pmid] += 1
    return {"pmids": len(lookup), "pmids_with_doi": sum(bool(v) for v in lookup.values()),
            "retrieved_utc": snapshot["retrieved_utc"], "rows": dict(status),
            "comparable_rows": status["agrees"] + status["conflicts"],
            "conflict_pmids": len(conflicts_by_id), "conflicts_by_pmid": dict(conflicts_by_id),
            "thrombin_doi_agreements": sum(r.local_doi in lookup[r.pmid] for r in rows if r.thrombin)}


def scale(r: Entry) -> D:
    if r.form != "single" or r.number is None:
        raise ValueError("Requires exactly one positive, unit-bearing central estimate")
    return max(r.values[0], r.number) / min(r.values[0], r.number)


def concordance(rows: list[Entry]) -> dict:
    delta = [scale(r) for r in rows]
    return {"n": len(rows), "equal": delta.count(1), "unequal": sum(x != 1 for x in delta),
            "within_1pct_multiplicative": sum(x <= D("1.01") for x in delta),
            "within_5pct_multiplicative": sum(x <= D("1.05") for x in delta),
            "at_least_2x": sum(x >= 2 for x in delta),
            "at_least_10x": sum(x >= 10 for x in delta),
            "at_least_1000x": sum(x >= 1000 for x in delta),
            "maximum_factor": six(max(delta))}


def publication_sensitivity(rows: list[Entry]) -> dict:
    # PMID is a clustering key, not proof that separate reports are independent.
    groups = defaultdict(list)
    for r in rows:
        if r.pmid:
            groups[r.pmid].append(r)
    sizes = [len(g) for g in groups.values()]
    events = [sum(scale(r) >= 10 for r in g) for g in groups.values()]
    denominator = sum(sizes)
    excluded = [(sum(events) - c) / (denominator - n)
                for n, c in zip(sizes, events, strict=True)]
    # Only compare rates within a PMID if both unit conventions actually occur.
    mixed = [g for g in groups.values() if len({FACTORS[r.unit] != 1 for r in g}) == 2]
    same = [[r for r in g if FACTORS[r.unit] == 1] for g in mixed]
    converted = [[r for r in g if FACTORS[r.unit] != 1] for g in mixed]

    def fraction(g):
        return D(sum(scale(r) >= 10 for r in g)) / D(len(g))

    diffs = [fraction(b) - fraction(a) for a, b in zip(same, converted, strict=True)]
    overlap = {"papers": len(mixed),
               "unit_factor_1": concordance([r for g in same for r in g]),
               "unit_factor_not_1": concordance([r for g in converted for r in g]),
               "higher": sum(x > 0 for x in diffs), "lower": sum(x < 0 for x in diffs),
               "ties": diffs.count(0),
               "equal_pmid_weight_rate_difference": six(sum(diffs) / len(diffs))}
    return {
        "rows_with_pmid": denominator, "rows_without_pmid": len(rows) - denominator,
        "papers": len(sizes), "papers_any_10x": sum(c > 0 for c in events),
        "papers_any_1000x": sum(any(scale(r) >= 1000 for r in g) for g in groups.values()),
        "rows_10x": sum(events), "max_rows_10x_from_one_paper": max(events),
        "equal_pmid_weight_10x_fraction": six(sum(c / n for c, n in zip(events, sizes, strict=True)) / len(sizes)),
        "min_and_max_fraction_after_dropping_any_one_pmid": [six(min(excluded)), six(max(excluded))],
        "within_publication_10x": overlap,
    }


def interval_policy(r: Entry) -> str:
    a, b = r.values
    if not a < b or not r.number:
        raise ValueError("Invalid interval")
    if r.number == a:
        return "lower_endpoint"
    if r.number == b:
        return "upper_endpoint"
    if 2 * r.number == a + b:
        return "arithmetic_midpoint"
    if r.number ** 2 == a * b:
        return "geometric_midpoint"
    return "other"


def multiple_estimates(rows: list[Entry]) -> dict:
    # The unit-free series is tabulated separately until matched to the original table.
    method_rows = [r for r in rows if r.form == "two_methods"]
    independent = defaultdict(list)
    for r in method_rows:
        independent[r.pmid].append(r.values)
    summary = {}
    for kind in ["two_contexts_or_components", "two_methods", "two_methods_unit_absent", "pooled_values"]:
        sub = [r for r in rows if r.form == kind]
        if any(len(r.values) != 2 for r in sub):
            raise ValueError("Expected two readings")
        summary[kind] = {"n": len(sub), "unique_numeric_pairs": len({r.values for r in sub}),
                         "first_matches": sum(r.number == r.values[0] for r in sub),
                         "second_matches": sum(r.number == r.values[1] for r in sub),
                         "first_larger": sum(r.values[0] > r.values[1] for r in sub)}
    contextual = [r for r in rows if r.form in
                  ("two_methods", "two_methods_unit_absent", "two_contexts_or_components")]
    return {"first_position": summary,
            "nonpool_two_readings": {"rows": len(contextual),
                                     "papers": len({r.pmid for r in contextual}),
                                     "first_matches": sum(r.number == r.values[0] for r in contextual),
                                     "first_larger": sum(r.values[0] > r.values[1] for r in contextual)},
            "two_methods_explicit_units": paired(r.values for r in method_rows),
            "method_publications": len(independent),
            "method_median_by_publication_summary": span(
                median(max(x) / min(x) for x in values) for values in independent.values()),
            "method_first_is_smaller_in_every_row": sum(
                all(x < y for x, y in rows) for rows in independent.values())}


def utexas(rows: list[Entry], lookup: dict) -> dict:
    numeric = [r for r in rows if r.number is not None]
    point = [r for r in numeric if r.form == "single"]
    intervals = [r for r in rows if r.form == "interval"]
    bounds = [r for r in rows if r.form in ("lower_bound", "upper_bound")]
    return {
        "rows": len(rows), "numeric": len(numeric),
        "forms": dict(Counter(r.form for r in rows)),
        "numeric_forms": dict(Counter(r.form for r in numeric)),
        "single": concordance(point),
        "by_unit": {u: concordance([r for r in point if r.unit == u]) for u in sorted({r.unit for r in point})},
        "by_conversion": {
            "unit_factor_1": concordance([r for r in point if FACTORS[r.unit] == 1]),
            "unit_factor_not_1": concordance([r for r in point if FACTORS[r.unit] != 1]),
        },
        "sensitivity": {
            "without_approximation_sign": concordance([r for r in point if not r.approximate]),
            "without_nmol_per_ml": concordance([r for r in point if r.unit != "nmol/mL"]),
            "doi_agrees": concordance([r for r in point if r.pmid and r.local_doi in lookup[r.pmid]]),
            "by_publication": publication_sensitivity(point),
        },
        "discrepancy_papers": conflicts(point),
        "intervals": {"rows": len(intervals), "policy": dict(Counter(map(interval_policy, intervals))),
                      "pmids": len({r.pmid for r in intervals})},
        "bounds": {"rows": len(bounds), "column_equals_limit": sum(r.values[0] == r.number for r in bounds)},
        "multiple": multiple_estimates(rows),
    }


def analyze() -> dict:
    rows = source_rows()
    inputs = inventory()
    snapshot = read_notes(SNAPSHOT.name)
    sources = read_notes("primary.json")
    if len(rows) != inputs["utexas_aptamers.csv"]["rows"]:
        raise ValueError("Incomplete cohort")
    files = [HERE / name for name in ("study.py", "bibliography.py", "forms.py",
             "published.py", "inventory.py", "primary.json", "discrepancies.json")]
    files.append(SNAPSHOT)
    return {
        "analysis_version": "1.0", "seed": None, "deterministic": True,
        "input_hashes": {p.name: sha(p) for p in files}, "inputs": inputs,
        "bibliography": references(rows, snapshot),
        "utexas": utexas(rows, snapshot["dois_by_pmid"]), "thrombin": thrombin(rows, sources["thrombin"]),
        "published": published(rows, sources),
    }


def main() -> None:
    result = analyze()
    dest = HERE / "results.json"
    blob = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if sys.argv[1:] == ["--check"]:
        if dest.read_text(encoding="utf-8") != blob:
            raise SystemExit("Stored findings differ from recomputation")
        print("Verified complete offline recomputation.")
        return
    if sys.argv[1:]:
        raise SystemExit("Expected no arguments or --check")
    dest.write_text(blob, encoding="utf-8", newline="\n")
    run = {"python": platform.python_version(), "implementation": platform.python_implementation(),
           "os": platform.system(), "machine": platform.machine(),
           "libraries": "Python standard library only for analysis",
           "results_sha256": sha(dest), "random_seed": None,
           "command": "python -m scripts.measurement_research.study"}
    (HERE / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Analyzed", result["utexas"]["rows"], "UTexas rows and",
          len(result["inputs"]) - 1, "additional source files. DOI snapshot:",
          result["bibliography"]["pmids"], "PMIDs.")
    print("Human thrombin:", result["thrombin"]["human_only"])
    print("Unit check:", result["utexas"]["single"])


if __name__ == "__main__":
    main()
