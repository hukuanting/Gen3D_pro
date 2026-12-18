"""Reconciliations against explicitly transcribed published measurements."""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal as D
from statistics import median
import json

from .bibliography import HERE
from .forms import Entry


def read_notes(filename: str) -> dict:
    return json.loads((HERE / filename).read_text(encoding="utf-8"), parse_float=D)


def six(value) -> float:
    return round(float(value), 6)


def span(values) -> dict:
    values = list(values)
    if not values:
        raise ValueError("Empty comparison")
    return {"minimum": six(min(values)), "median": six(median(values)), "maximum": six(max(values))}


def paired(observations) -> dict:
    obs = [(D(str(x)), D(str(y))) for x, y in observations]
    if not obs or min(min(pair) for pair in obs) <= 0:
        raise ValueError("Only positive paired estimates can be compared")
    ratios = [max(x, y) / min(x, y) for x, y in obs]
    return {"n": len(obs), "absolute_ratio": span(ratios),
            "first_larger": sum(x > y for x, y in obs), "second_larger": sum(x < y for x, y in obs),
            "ties": sum(x == y for x, y in obs), "at_least_2x": sum(r >= 2 for r in ratios),
            "at_least_10x": sum(r >= 10 for r in ratios)}


def thrombin(rows: list[Entry], sources: dict) -> dict:
    selected = [r for r in rows if r.thrombin]
    if set(r.pmid for r in selected) != set(sources):
        raise ValueError("Missing publication review")
    audit = []
    human_matches = 0
    for pmid, note in sources.items():
        records = [r for r in selected if r.pmid == pmid]
        forms = Counter(r.form for r in records)
        pure = [r for r in records if r.thrombin == "human"]
        quantitative = [r for r in records if r.form == "single"]
        if any(r.number != r.values[0] for r in quantitative):
            raise ValueError("Thrombin numeric and text columns diverge")
        # Only an exact multiset match, without inferred molecular assignments.
        cited = note.get("centres_nm", [])
        if cited and Counter(cited) != Counter(r.number for r in quantitative):
            raise ValueError("Primary-source transcription does not match")
        if "range_nm" in note and not all(
            r.form == "interval" and list(r.values) == note["range_nm"] and
            sum(r.values) / D(2) == r.number for r in records
        ):
            raise ValueError("Published interval mismatch")
        if "paired_species_nm" in note and not (
            len(records) == 1 and records[0].thrombin == "mixed" and
            list(records[0].values) == note["paired_species_nm"]
        ):
            raise ValueError("Mixed-species pair mismatch")
        if cited and len(pure) == len(records):
            human_matches += len(cited)
        audit.append({"pmid": pmid, "rows": len(records), "human_only": len(pure),
                      "forms": dict(forms), "numeric": sum(r.number is not None for r in records),
                      "matched_central_estimates": len(cited)})
    human = [r for r in selected if r.thrombin == "human"]
    return {
        "all_rows": len(selected), "species": dict(Counter(r.thrombin for r in selected)),
        "forms": dict(Counter(r.form for r in selected)), "papers": audit,
        "human_only": {"all_rows": len(human), "papers": len({r.pmid for r in human}),
                       "numeric": sum(r.number is not None for r in human),
                       "single": sum(r.form == "single" for r in human),
                       "forms": dict(Counter(r.form for r in human)),
                       "matched_central_estimates": human_matches,
                       "papers_with_matched_centres": sum(
                           bool(a["matched_central_estimates"] and a["human_only"]) for a in audit),
                       "unresolved_centres": sum(r.form == "single" for r in human) - human_matches},
    }


def published(rows: list[Entry], source: dict) -> dict:
    study = source["cell_rna"]
    grid = study["cells"]
    if len(grid) != 8 or any(len(r) != 4 for r in grid):
        raise ValueError("Incomplete RNA table")
    codes = {"ND": "not_detected", "-": "not_determined"}
    statuses = Counter("quantified" if isinstance(x, list) else codes[x] for row in grid for x in row)
    positive = [row for row in grid if all(isinstance(x, list) for x in row[:2])]
    pairs = [tuple(cell[0] for cell in row[:2]) for row in positive]
    expected = {tuple(cell[0] for cell in row[:2]): tuple(cell[1] for cell in row[:2]) for row in positive}
    db = [r for r in rows if r.pmid == study["pmid"]]
    if (len(expected) != len(pairs) or Counter(r.values for r in db) != Counter(pairs)
            or set(r.form for r in db) != {"two_methods_unit_absent"}):
        raise ValueError("Unable to reconcile published pairs one-to-one")
    matches = sum(x == y for r in db for x, y in zip(r.spread, expected[r.values], strict=True))
    quantified_controls = [cell for r in positive for cell in r[2:] if isinstance(cell, list)]
    # The first target column and both control columns use the same readout.
    control_ratios = [D(x[0]) / D(row[0][0]) for row in positive
                      for x in row[2:] if isinstance(x, list)]
    cells = {"cells": dict(statuses), "target_pairs": paired(pairs),
             "target_positive_with_quantified_control": sum(
                 any(isinstance(x, list) for x in row[2:]) for row in positive),
             "target_positive_control_slots": 2 * len(positive),
             "quantified_controls_on_positive_rows": len(quantified_controls),
             "matched_readout_control_target_ratios": [six(v) for v in control_ratios],
             "undetected_controls_on_positive_rows": sum(x == "ND" for r in positive for x in r[2:]),
             "target_undetected_both": sum(r[:2] == ["ND", "ND"] for r in grid),
             "matched_centres": 2 * len(db), "matched_plus_minus": matches,
             "primary_doi_conflicts": sum(r.local_doi != study["doi"] for r in db)}
    nb = source["nanobody"]
    nb_pairs = list(zip(nb["table_2_primary_nm"], nb["table_3_primary_nm"], strict=True))
    readout = source["thrombin_readout"]
    crystal = source["thrombin_crystal"]["observations"]
    blood = source["thrombin_rna"]
    controls = blood["other_human_controls_nm"]
    if not all(x.startswith(">") for x in controls):
        raise ValueError("Censoring must be explicit")
    bounds = [D(x[1:]) / D(blood["target_nm"]) for x in controls]
    cross = source["thrombin"]["11735341"]["paired_species_nm"]
    return {
        "cell_rna": cells,
        "thrombin_crystal": {"complexes": len(crystal), "papers": 1,
                             "resolution_angstrom": [six(x) for x, _, _ in crystal],
                             "r_free_minus_r_work": [six(z - y) for _, y, z in crystal]},
        "thrombin_rna": {"censored_related_controls": len(controls),
                         "control_ratio_strict_lower_bound": six(min(bounds)),
                         "precursor_over_target_ratio": six(D(blood["precursor_nm"]) / D(blood["target_nm"]))},
        "mixed_species": {"publication": "11735341", "paired_estimates": len(cross),
                          "within_pair_ratio": six(max(cross) / min(cross))},
        "thrombin_readout": {
            "central_estimates": sum(len(row) for key in ("table_2", "table_3", "table_4")
                                     for row in readout[key]),
            "table_2_within_material_max_min": sorted(six(max(r) / min(r)) for r in readout["table_2"]),
            "paired": paired(readout["table_3"]),
            "table_4": paired(readout["table_4"]),
        },
        "nanobody": {"pairs": paired(nb_pairs),
                     "total_table_rows": 2 * len(nb_pairs) + nb["table_2_extra_rows"] + nb["table_3_extra_rows"],
                     "other_protein_rows": nb["table_2_extra_rows"],
                     "other_complex_rows": nb["table_3_extra_rows"]},
    }


def conflicts(rows: list[Entry]) -> dict:
    # Bookkeeping for every paper with a discrepancy. An exact match must
    # be unique in both the paper's ambiguous rows and its other comparable rows.
    screened = read_notes("discrepancies.json")["publications"]
    groups = defaultdict(list)
    for r in rows:
        if r.form == "single" and r.number is not None and r.number != r.values[0]:
            groups[r.pmid].append(r)
    if set(groups) != set(screened):
        raise ValueError("Review must include every discrepant PMID")
    counts = Counter()
    reviewed = []
    for pmid, group in sorted(groups.items()):
        note = screened[pmid]
        if len(group) != note["rows"]:
            raise ValueError("Review denominator changed")
        label = note["decision"]
        outcome = Counter()
        if "printed_nm" in note:
            observed = list(note["printed_nm"])
            used = set()
            reference = [r for r in rows if r.form == "single" and r.number and r.pmid == pmid]
            for n in observed:
                which = [r for r in reference if n in (r.number, r.values[0])]
                if not which and label == "mixed" and len(group) == len(observed):
                    outcome["neither_in_paper_set"] += 1
                    continue
                if len(which) != 1 or which[0] not in group or which[0] in used:
                    raise ValueError("Non-unique correspondence in primary evidence")
                hit = which[0]
                used.add(hit)
                outcome["text_centre" if n == hit.values[0] else "numeric_column"] += 1
            outcome["unresolved"] += len(group) - len(observed)
        elif "interval_nm" in note:
            lo, hi = note["interval_nm"]
            if not all(lo <= r.number <= hi and not (lo <= r.values[0] <= hi) for r in group):
                raise ValueError("Unexpected interval compatibility")
            outcome["numeric_in_range_only"] = len(group)
        else:
            outcome[label] = len(group)
        if sum(outcome.values()) != len(group):
            raise ValueError("Unallocated discrepancy")
        counts.update(outcome)
        reviewed.append({"pmid": pmid, "rows": len(group), "evidence": dict(+outcome)})
    return {"rows": sum(counts.values()), "publications": len(groups),
            "outcomes": dict(+counts), "review": reviewed}
