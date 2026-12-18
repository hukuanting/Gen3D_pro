"""Audit the archived thrombin case. No generation, folding or sequence export.

Run from the repository root with Python and PyMuPDF. A positive identity
match would not by itself establish a model run, an assay or a binding site.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import io
import itertools
import json
import math
import os
import platform
import re
import statistics
import subprocess
from pathlib import Path


IDS = {f"E{site}-{n}" for site in (1, 2) for n in (1, 2, 3)}
FIG47_SHA = "6704cdfdd16630e650715b57063b8d875d26769a533838b0e6321045d93c7c65"
REVIEWED_PDF_SHA = "a0c7cddec095f359a5b2bf1477e9656537f93eafa9fc5d4e51093af2910049b5"
HISTORICAL_COMMIT = "fcd3f8ae5616774c2be87bfaacffd40dfd2e18cd"


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def norm(value):
    # Exact full-length identity, never match fragments or infer missing bases.
    normalized = (value or "").strip().upper()
    ensure(re.fullmatch("[ACGT]+", normalized), "Invalid archived sequence field")
    return normalized


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def unique_index(pairs):
    result = {}
    for key, value in pairs:
        ensure(key not in result, "Duplicate record ID")
        result[key] = value
    return result


def parse_paper(path):
    import fitz

    with fitz.open(path) as doc:
        def page(number):
            return " ".join(doc[number - 1].get_text().split())

        seq_rows = re.findall(r"(E[12]-[123])\s+(\d+)\s*nt\s+([ACGT]+)", page(67) + " " + page(68))
        ensure(all(len(s) == int(n) for _, n, s in seq_rows), "Table 3 length mismatch")
        seqs = unique_index((key, norm(s)) for key, _, s in seq_rows)
        fits = unique_index(
            (key, (float(three), float(five))) for key, five, three in re.findall(
                r"(E[12]-[123]) (\d+\.\d+) nM (\d+\.\d+) nM", page(82)
            )
        )
        ensure(set(seqs) == set(fits) == IDS, "Unexpected or incomplete reference cohort")
        ensure(len(set(seqs.values())) == len(IDS), "Duplicate reference sequences")
        image_hashes = {sha256(doc.extract_image(row[0])["image"]) for row in doc[86].get_images()}
        ensure(FIG47_SHA in image_hashes, "Figure 47 changed; visually recheck the transcription")
        ensure("HSA" in page(87) and "exosite" in page(91), "Unexpected evidence pages")
        return seqs, fits


def check_reference(ui_path, table, seqs, fits):
    tree = ast.parse(ui_path.read_text(encoding="utf-8-sig"))
    literal = [node.value for node in tree.body if isinstance(node, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "FINAL_SPR_EVIDENCE" for t in node.targets)]
    ensure(len(literal) == 1 and isinstance(literal[0], ast.Dict), "Reference dictionary not found")
    mapping = ast.literal_eval(literal[0])
    ensure(len(mapping) == len(literal[0].keys), "Duplicate paper keys")
    by_paper = unique_index((r["paper_id"], r) for r in table)
    ensure(set(by_paper) == set(mapping) and len(mapping) == len(IDS), "Paper cohort changed")
    ensure({r["candidate_id"] for r in mapping.values()} == IDS, "Inconsistent candidate identities")
    for paper_id, row in mapping.items():
        item = row["candidate_id"]
        structure = by_paper[paper_id]
        ensure(int(structure["model_index"]) == 0, "Unexpected structure index")
        ensure(norm(structure["aptamer_sequence"]) == seqs[item], "Table 3 identity mismatch")
        ensure((row["apparent_kd_nm"], row["five_concentration_kd_nm"]) == fits[item],
               "Table 6 numeric mismatch")


def fit_sensitivity(fits):
    values = list(fits.values())
    ensure(len(values) >= 2 and all(math.isfinite(v) and v > 0 for pair in values for v in pair),
           "Missing or nonpositive fit")
    ratios = [five / three for three, five in values]
    products = [(a - c) * (b - d) for (a, b), (c, d) in itertools.combinations(values, 2)]
    return {
        "n_paired_candidates": len(values),
        "median_within_candidate_five_over_three": round(statistics.median(ratios), 4),
        "range_five_over_three": [round(min(ratios), 4), round(max(ratios), 4)],
        "reversed_pairs": sum(x < 0 for x in products),
        "tied_pairs": sum(x == 0 for x in products),
        "total_pairs": len(products),
    }


def archive_stats(paths, references):
    seen = set()
    stats = {}
    for name, path in paths.items():
        rows = read_rows(path)
        ensure(rows, "Empty archive")
        raw = [(row["sequence"] or "").strip().upper() for row in rows]
        ensure(all(re.fullmatch("[ACGTN]+", s) for s in raw), "Malformed archive row")
        values = {s for s in raw if "N" not in s}
        stats[name] = {"rows": len(rows), "distinct_unambiguous": len(values),
                       "ambiguous_rows_excluded": sum("N" in s for s in raw),
                       "reference_matches": len(references & values)}
        seen.update(values)
    return {"tables": stats, "distinct_union": len(seen), "reference_matches": len(references & seen)}


def verify_manifest(rows, top, summary, aggregate):
    """Reject inconsistent archives before counting reference identities."""
    ensure(rows and top and top == rows[:len(top)], "Historical shortlist is not the ranked prefix")
    ensure(len(set(rows)) == len(rows) == aggregate["deduped_candidate_count"],
           "Historical ranked count or uniqueness mismatch")
    ensure(norm(summary["top_sequence"]) == norm(aggregate["top_sequence"]) == rows[0],
           "Historical run and table identifiers disagree")
    ensure(summary["candidate_mode"] == aggregate["candidate_mode"],
           "Historical candidate modes disagree")


def git_evidence(root, seqs):
    """Read pinned blobs in memory, without restoring any tables or loading weights."""
    digests = {}
    runs = {}
    union = set()
    all_hits = set()
    short_hits = set()

    def read_blob(relative):
        spec = f"{HISTORICAL_COMMIT}:sandbox/new_model/artifacts/inference/{relative}"
        blob = subprocess.check_output(
            ["git", "--no-replace-objects", "cat-file", "blob", spec], cwd=root,
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
        )
        digests[relative] = sha256(blob)
        return blob.decode("utf-8-sig")

    for label in ("official_v3_hd1_final", "official_v3_hd22_final"):
        base = label + "/ALL_SITES/"
        summary = json.loads(read_blob(label + "/design_summary.json"))
        aggregate = json.loads(read_blob(base + "all_site_summary.json"))
        rows, top = (
            [norm(row["sequence"]) for row in csv.DictReader(
                io.StringIO(read_blob(base + prefix + "_candidates_all_sites.csv"))
            )] for prefix in ("ranked", "top")
        )
        verify_manifest(rows, top, summary, aggregate)
        version = summary["generator_ckpt"].replace(chr(92), "/").split("/")[-2]
        ensure(version == "generator_dpo_official_v3", "Unexpected historical checkpoint reference")
        pool, shortlist = set(rows), set(top)
        matches = {k for k, s in seqs.items() if s in pool}
        selected = {k for k, s in seqs.items() if s in shortlist}
        runs[label] = {
            "ranked_count": len(rows), "shortlist_count": len(top),
            "reference_ids_in_ranked": sorted(matches),
            "reference_ids_in_shortlist": sorted(selected),
            "generator_version_as_recorded": version,
            "checkpoint_digest_recorded": bool(summary.get("generator_ckpt_sha256")),
        }
        union.update(pool)
        all_hits.update(matches)
        short_hits.update(selected)
    return {
        "commit": HISTORICAL_COMMIT, "blob_sha256": digests, "runs": runs,
        "distinct_union": len(union), "reference_matches": len(all_hits),
        "reference_matches_in_shortlists": len(short_hits),
    }


def audit(root):
    import fitz

    files = {}

    def source(path):
        p = root / path
        files[p.relative_to(root).as_posix()] = sha256(p.read_bytes())
        return p

    paper = source("09_publication/exports/碩士論文_2.pdf")
    ensure(sha256(paper.read_bytes()) == REVIEWED_PDF_SHA,
           "This thesis revision needs a new manual review of the limitations and figure")
    seqs, fits = parse_paper(paper)
    table = source("09_publication/paper/analysis/structure_prediction_metrics_top_models.csv")
    check_reference(source("08_application/ui/science.py"), read_rows(table), seqs, fits)
    out = Path("06_inference/outputs")
    paths, manifests = {}, {}
    for name, subdir in (("thesis", "thesis_len1_40_workflow/design"), ("ui", "ui_design")):
        folder = out / subdir
        info = json.loads(source(folder / "design_summary.json").read_text(encoding="utf-8-sig"))
        ranked = source(folder / "ALL_SITES/ranked_candidates_all_sites.csv")
        top = source(folder / "ALL_SITES/top_candidates_all_sites.csv")
        ensure({norm(r["sequence"]) for r in read_rows(top)} <=
               {norm(r["sequence"]) for r in read_rows(ranked)}, "Top list has untracked rows")
        paths[name] = ranked
        manifests[name] = {
            "ranking_mode": info["ranking_mode"], "candidate_mode": info["candidate_mode"],
            "top_subset_rows": len(read_rows(top)),
            "checkpoint_digest_recorded": bool(info.get("generator_ckpt_sha256")),
        }
    paths["ui_inference"] = source(out / "ui_inference/designed_aptamers_thrombin.csv")
    paths["final_screen"] = source(out / "final_screening_results/FINAL_DRUG_CANDIDATES_REPORT.csv")
    return {
        "scope": "retrospective evidence only",
        "environment": {"python": platform.python_version(), "PyMuPDF": fitz.VersionBind},
        "reference": {"table_3_sequences_confirmed": len(seqs), "table_6_paired_fits_confirmed": len(fits)},
        "archived_runs": manifests,
        "archive_identity": archive_stats(paths, set(seqs.values())),
        "historical_git_identity": git_evidence(root, seqs),
        "fit_sensitivity": fit_sensitivity(fits),
        "background_control": {
            "method": "Visual transcription of Figure 47, PDF page 87. Direction only. No raw traces.",
            "figure_sha256": FIG47_SHA,
            "panels_per_concentration": 6,
            "thrombin_above_hsa_panel_counts_by_nm": {"1": 5, "5": 6, "10": 6, "50": 6, "100": 6},
        },
        "site_evidence": {
            "source": "Author limitations, PDF pages 89 and 91; manually reviewed.",
            "independently_confirmed_exosite_in_reviewed_sources": False,
            "interpretation": "Exact historical identity is not physical confirmation of the design site.",
        },
        "file_sha256": files,
    }


if __name__ == "__main__":
    report = audit(Path(__file__).resolve().parents[2])
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False))
