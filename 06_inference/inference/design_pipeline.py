from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data_prep import build_finetune_feature_dataset as bffd
from scripts.data_prep import build_lock_feature_dataset as blfd
from .predictor import AptamerPredictor
from .generator_inference import AptamerGenerator
from ..utils.generator_metrics import compute_specificity_scores


def _dbg(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[design_pipeline {ts}] {msg}", flush=True)

def _ui_step(step_name: str):
    print(f"__STEP__{step_name}", flush=True)

def _ui_progress(current: int, total: int):
    print(f"__PROGRESS__{current}/{total}", flush=True)


def _clean_dna(seq: str) -> str:
    seq = str(seq or "").strip().upper().replace("U", "T")
    out = []
    for ch in seq:
        out.append(ch if ch in {"A", "C", "G", "T"} else "N")
    return "".join(out)


def _gc_fraction(seq: str) -> float:
    seq = _clean_dna(seq)
    if not seq:
        return 0.0
    return float(seq.count("G") + seq.count("C")) / float(len(seq))


def _max_homopolymer_run(seq: str) -> int:
    seq = _clean_dna(seq)
    if not seq:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def _g4_motif_count(seq: str) -> int:
    seq = _clean_dna(seq)
    if len(seq) < 12:
        return 0
    pattern = re.compile(r"(?=(G{2,}[ACGT]{1,7}G{2,}[ACGT]{1,7}G{2,}[ACGT]{1,7}G{2,}))")
    return len(pattern.findall(seq))


def _length_sweep_targets(
    target_min_len: int,
    target_max_len: int,
    step: int = 5,
) -> list[int]:
    lo = max(1, int(target_min_len))
    hi = max(lo, int(target_max_len))
    seq = list(range(lo, hi + 1, max(1, int(step))))
    if not seq or seq[-1] != hi:
        seq.append(hi)
    if lo not in seq:
        seq.insert(0, lo)
    preferred = [length for length in seq if 30 <= length <= 80]
    tail = [length for length in seq if length not in preferred]
    ordered = preferred + tail
    seen = set()
    out = []
    for length in ordered:
        if length not in seen:
            seen.add(length)
            out.append(length)
    return out


def _sequence_developability(
    seq: str,
    gc_soft_min: float = 0.35,
    gc_soft_max: float = 0.75,
    max_homopolymer: int = 5,
) -> dict[str, float]:
    clean = _clean_dna(seq)
    gc = _gc_fraction(clean)
    homopolymer = _max_homopolymer_run(clean)
    g4_count = _g4_motif_count(clean)
    gc_penalty = 0.0
    if clean:
        if gc < float(gc_soft_min):
            gc_penalty = float(gc_soft_min) - gc
        elif gc > float(gc_soft_max):
            gc_penalty = gc - float(gc_soft_max)
    homo_penalty = max(0.0, float(homopolymer - int(max_homopolymer)))
    developability_penalty = gc_penalty + 0.25 * homo_penalty
    return {
        "gc_fraction": gc,
        "max_homopolymer_run": float(homopolymer),
        "g4_motif_count": float(g4_count),
        "developability_penalty": float(developability_penalty),
    }


def _sanitize_candidate_pool(
    candidates: list[str],
    target_min_len: int,
    target_max_len: int,
) -> tuple[list[str], bool]:
    clean = []
    seen = set()
    for seq in candidates:
        seq = _clean_dna(seq)
        if not seq or "N" in seq or seq in seen:
            continue
        seen.add(seq)
        clean.append(seq)
    filtered = [seq for seq in clean if target_min_len <= len(seq) <= target_max_len]
    if filtered:
        return filtered, False
    return clean, True


def _extract_complex_dna_sequences(complex_path: Path) -> list[dict[str, str]]:
    _dbg(f"Loading complex structure for DNA extraction: {complex_path}")
    structure = bffd._load_structure(complex_path)
    model = next(structure.get_models())
    out: list[dict[str, str]] = []
    for ch in model.get_chains():
        dna_res, _ = blfd._collect_residue_atoms(ch, blfd._is_dna_res)
        if not dna_res:
            continue
        seq = _clean_dna(blfd._extract_dna_seq(ch))
        if not seq:
            continue
        out.append({"dna_chain_id": str(ch.id), "sequence": seq})
    _dbg(f"Extracted {len(out)} DNA chains from complex.")
    return out


def _mutate_sequence(seed: str, max_variants: int, rng: random.Random) -> list[str]:
    bases = ["A", "C", "G", "T"]
    seed = _clean_dna(seed)
    if not seed:
        return []
    variants: set[str] = set()

    # single-point substitutions
    all_single = []
    for i, ch in enumerate(seed):
        if ch not in bases:
            continue
        for b in bases:
            if b != ch:
                all_single.append(seed[:i] + b + seed[i + 1 :])
    rng.shuffle(all_single)
    for s in all_single[: max_variants]:
        variants.add(s)

    # simple end trims/extensions around the observed sequence
    if len(variants) < max_variants and len(seed) > 8:
        variants.add(seed[1:])
        variants.add(seed[:-1])
    while len(variants) < max_variants and len(seed) < 64:
        b = rng.choice(bases)
        if rng.random() < 0.5:
            variants.add(seed + b)
        else:
            variants.add(b + seed)

    variants.discard(seed)
    return list(variants)[:max_variants]


def _load_candidate_library(
    metadata_path: Path,
    min_len: int,
    max_len: int,
    seed_sequences: list[str],
    max_mutants_per_seed: int,
    random_seed: int,
) -> list[str]:
    _dbg(f"Loading candidate library from metadata: {metadata_path}")
    df = pd.read_parquet(metadata_path)
    seqs = []
    if "aptamer_sequence_model" in df.columns:
        for seq in df["aptamer_sequence_model"].astype(str).tolist():
            seq = _clean_dna(seq)
            if min_len <= len(seq) <= max_len and "N" not in seq:
                seqs.append(seq)
    rng = random.Random(random_seed)
    extra = []
    for seed in seed_sequences:
        seed = _clean_dna(seed)
        if min_len <= len(seed) <= max_len and seed and "N" not in seed:
            extra.append(seed)
        extra.extend(_mutate_sequence(seed, max_mutants_per_seed, rng))
    all_seqs = []
    seen = set()
    for seq in extra + seqs:
        if seq and seq not in seen and min_len <= len(seq) <= max_len and "N" not in seq:
            seen.add(seq)
            all_seqs.append(seq)
    _dbg(f"Candidate library size after seed/mutation/dedup: {len(all_seqs)}")
    return all_seqs


def _manual_residue_site_components(
    ctx: dict[str, Any],
    pure_keys: set[tuple[str, int]],
    min_cluster_size: int = 2,
    seed_expand_radius: float = 5.0,
    merge_cutoff: float = 10.0,
) -> list[set[tuple[str, int]]]:
    """Cluster manually supplied residues with the same 3D surface logic used for complex-derived sites."""
    lookup = ctx.get("lookup", {})
    all_residue_centers = ctx.get("all_residue_centers", {})
    filtered = {k for k in pure_keys if k in lookup and k in all_residue_centers}
    if not filtered:
        return []

    allowed_chains = {ch for ch, _ in filtered}
    expanded_keys = bffd._expand_seed_residues(
        filtered,
        all_residue_centers,
        allowed_chains=allowed_chains,
        radius=float(seed_expand_radius),
    )
    surface_keys = {
        k
        for k, r in lookup.items()
        if k[0] in allowed_chains and float(getattr(r, "sasa", 0.0)) > 5.0
    }
    clusters = blfd._site_clusters_3d_surface(
        contact_res_keys=expanded_keys,
        all_residue_centers=all_residue_centers,
        surface_keys=surface_keys,
        link_cutoff=8.0,
    )
    clusters = bffd._merge_tiny_clusters(
        clusters,
        all_residue_centers,
        min_cluster_size=int(min_cluster_size),
        merge_cutoff=float(merge_cutoff),
    )
    clusters = bffd._filter_complex_site_clusters(
        clusters,
        min_cluster_size=int(min_cluster_size),
    )

    out = []
    seen = set()
    for comp in clusters:
        comp = {k for k in comp if k in lookup and k in all_residue_centers}
        if not comp:
            continue
        sig = tuple(sorted(comp))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(comp)
    return out or [filtered]


def _build_site_graphs(
    complex_path: Path,
    pure_path: Path,
    runtime_root: Path,
    esm_backend: str,
    esm_model_name: str,
    esm_device: str,
    esm2_target_dim: int,
    strict_physics: bool,
    apbs_exe: str,
    seed: int,
    residue_keys: str | None = None,
) -> list[dict[str, Any]]:
    _dbg(f"Preparing site graphs from complex={complex_path.name} pure={pure_path.name}")
    
    esm_encoder = None
    if esm_backend == "fair_esm":
        esm_encoder = blfd._FairESMEncoder(model_name=esm_model_name, device=esm_device)
    elif esm_backend == "transformers":
        esm_encoder = blfd._ESM2Encoder(model_name=esm_model_name, device=esm_device)

    _dbg("Building protein context...")
    ctx = bffd._prepare_protein_context(
        pure_path=pure_path,
        pure_protein_id=str(pure_path.stem),
        esm_encoder=esm_encoder,
        esm2_target_dim=int(esm2_target_dim),
        seed=int(seed),
        runtime_root=runtime_root,
        apbs_exe=str(apbs_exe),
        strict_physics=bool(strict_physics),
    )

    sites: list[dict[str, Any]] = []

    if residue_keys and str(residue_keys).strip():
        _dbg(f"Manual residue keys provided: {residue_keys}")
        pure_keys = bffd._parse_residue_keys(str(residue_keys))
        if not pure_keys:
            raise ValueError(f"Failed to parse residue_keys: {residue_keys}")

        manual_components = _manual_residue_site_components(
            ctx,
            pure_keys,
            min_cluster_size=2,
            seed_expand_radius=5.0,
            merge_cutoff=10.0,
        )
        _dbg(f"Manual residues split into {len(manual_components)} site component(s).")
        for cidx, comp in enumerate(manual_components, start=1):
            site_id = f"ManualSite_S{cidx}" if len(manual_components) > 1 else "ManualSite"
            _dbg(f"Building graph for {site_id}: {len(comp)} pure contact residues")
            built = bffd._build_graph_from_site(
                ctx,
                comp,
                site_name=site_id,
                dna_length=0,
                complex_sup=None,
                allowed_patch_chains={ch for ch, _ in comp},
            )
            if built is not None:
                sites.append({
                    "dna_chain_id": "M",
                    "site_cluster_index": int(cidx),
                    "site_id": site_id,
                    "pure_contact_residues": bffd._stringify_residue_keys(set(comp)),
                    "complex_contact_residues": "",
                    "dna_length_chain": 0,
                    "graph": built["graph"],
                    "graph_meta": built["meta"],
                })
                _dbg(f"Built graph for {site_id}")
    else:
        _dbg("Loading chain-specific sites from complex...")
        row = {
            "record_id": f"INFER::{complex_path.stem}",
            "complex_structure_path": str(complex_path),
            "pure_protein_path": str(pure_path),
            "complex_id": str(complex_path.stem),
            "pure_protein_id": str(pure_path.stem),
            "source_entity_id": "",
        }
        chain_sites = bffd._load_chain_specific_sites(
            row=row,
            cutoff=5.0,
            seed_expand_radius=5.0,
            min_cluster_size=2,
            merge_cutoff=10.0,
            target_dna_chain_id=None,
        )
        _dbg(f"Found {len(chain_sites)} raw chain-site candidates.")

        for site in chain_sites:
            site_label = f"{site.get('dna_chain_id', '?')}_S{int(site.get('site_cluster_index', 1))}"
            pure_keys = set(site.get("pure_contact_keys", set()))
            if not pure_keys:
                _dbg(f"Skipping {site_label}: no pure_contact_keys")
                continue
            _dbg(f"Building graph for {site_label}: {len(pure_keys)} pure contact residues")
            built = bffd._build_graph_from_site(
                ctx,
                pure_keys,
                site_name=f"S{int(site.get('site_cluster_index', 1))}",
                dna_length=int(site.get("dna_length_chain", 0)),
                complex_sup=None,
                allowed_patch_chains={ch for ch, _ in pure_keys},
            )
            if built is None:
                _dbg(f"Skipping {site_label}: _build_graph_from_site returned None")
                continue
            sites.append(
                {
                    "dna_chain_id": str(site["dna_chain_id"]),
                    "site_cluster_index": int(site.get("site_cluster_index", 1)),
                    "site_id": f"{site['dna_chain_id']}_S{int(site.get('site_cluster_index', 1))}",
                    "pure_contact_residues": bffd._stringify_residue_keys(set(pure_keys)),
                    "complex_contact_residues": bffd._stringify_residue_keys(set(site.get("complex_contact_keys", set()))),
                    "dna_length_chain": int(site.get("dna_length_chain", 0)),
                    "graph": built["graph"],
                    "graph_meta": built["meta"],
                }
            )
            _dbg(f"Built graph for {site_label}")
    _dbg(f"Final built sites: {len(sites)}")
    return sites


def _score_candidates_against_site(
    predictor: AptamerPredictor,
    site: dict[str, Any],
    candidates: list[str],
    candidate_batch_size: int,
) -> pd.DataFrame:
    results = predictor.predict(site["graph"], candidates, batch_size=candidate_batch_size)
    df = pd.DataFrame(results)
    if df.empty:
        return pd.DataFrame(columns=["sequence", "compatibility_score", "kd_proxy"])
    df = df.rename(
        columns={
            "compatibility_score": f"{site['site_id']}__compatibility_score",
            "kd_proxy": f"{site['site_id']}__kd_proxy",
        }
    )
    return df


def _rank_all_site_candidates(
    predictor: AptamerPredictor,
    sites: list[dict[str, Any]],
    candidates: list[str],
    candidate_batch_size: int,
    target_min_len: int,
    target_max_len: int,
    developability_weight: float = 0.0,
    gc_soft_min: float = 0.35,
    gc_soft_max: float = 0.75,
    max_homopolymer: int = 5,
) -> pd.DataFrame:
    if not candidates:
        return pd.DataFrame()
    merged = pd.DataFrame({"sequence": candidates})
    compat_cols: list[str] = []
    kd_cols: list[str] = []
    for site in sites:
        site_df = _score_candidates_against_site(predictor, site, candidates, candidate_batch_size)
        merged = merged.merge(site_df, on="sequence", how="left")
        compat_cols.append(f"{site['site_id']}__compatibility_score")
        kd_cols.append(f"{site['site_id']}__kd_proxy")

    merged["candidate_length"] = merged["sequence"].astype(str).map(len)
    dev_rows = [
        _sequence_developability(
            str(seq),
            gc_soft_min=gc_soft_min,
            gc_soft_max=gc_soft_max,
            max_homopolymer=max_homopolymer,
        )
        for seq in merged["sequence"].astype(str).tolist()
    ]
    merged["gc_fraction"] = [float(r["gc_fraction"]) for r in dev_rows]
    merged["max_homopolymer_run"] = [float(r["max_homopolymer_run"]) for r in dev_rows]
    merged["g4_motif_count"] = [float(r["g4_motif_count"]) for r in dev_rows]
    merged["developability_penalty"] = [float(r["developability_penalty"]) for r in dev_rows]
    merged["min_compatibility_score"] = merged[compat_cols].min(axis=1)
    merged["mean_compatibility_score"] = merged[compat_cols].mean(axis=1)
    merged["mean_kd_proxy"] = merged[kd_cols].mean(axis=1)
    merged["all_site_score"] = 0.7 * merged["min_compatibility_score"] + 0.3 * merged["mean_compatibility_score"]
    if float(developability_weight) > 0.0:
        merged["final_ranking_score"] = merged["all_site_score"] - float(developability_weight) * merged["developability_penalty"]
        merged = merged.sort_values(
            ["final_ranking_score", "all_site_score", "min_compatibility_score", "mean_compatibility_score", "mean_kd_proxy", "candidate_length"],
            ascending=[False, False, False, False, True, True],
        ).reset_index(drop=True)
    else:
        merged = merged.sort_values(
            ["all_site_score", "min_compatibility_score", "mean_compatibility_score", "mean_kd_proxy", "candidate_length"],
            ascending=[False, False, False, True, True],
        ).reset_index(drop=True)
    return merged


def _rank_unscored_candidates(
    candidates: list[str],
    developability_gc_min: float = 0.35,
    developability_gc_max: float = 0.75,
    max_homopolymer: int = 5,
    developability_weight: float = 0.0,
    generator_scores: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Rank generated candidates without learned DNA scoring.

    This mode intentionally avoids predictor.predict(), so no DNA tower,
    compatibility head, or KD head is used for candidate ordering. When
    generator_scores are supplied, candidates are ranked by the generator's own
    conditional sequence likelihood first.
    """
    if not candidates:
        return pd.DataFrame()
    unique = list(dict.fromkeys(_clean_dna(seq) for seq in candidates if _clean_dna(seq)))
    generator_scores = generator_scores or {}
    rows = []
    for rank_input_order, seq in enumerate(unique):
        dev = _sequence_developability(
            seq,
            gc_soft_min=developability_gc_min,
            gc_soft_max=developability_gc_max,
            max_homopolymer=max_homopolymer,
        )
        row = {
            "sequence": seq,
            "candidate_length": int(len(seq)),
            "input_order": int(rank_input_order),
            **dev,
        }
        if seq in generator_scores:
            row.update(generator_scores[seq])
            generator_rank_log_prob = float(row.get("generator_rank_log_prob", row["generator_mean_log_prob"]))
            row["unscored_rank_score"] = generator_rank_log_prob - float(developability_weight) * float(row["developability_penalty"])
        else:
            row["unscored_rank_score"] = -float(row["developability_penalty"])
        rows.append(row)
    df = pd.DataFrame(rows)
    if "generator_mean_log_prob" in df.columns:
        return df.sort_values(
            [
                "unscored_rank_score",
                "generator_mean_log_prob",
                "generator_perplexity",
                "developability_penalty",
                "g4_motif_count",
                "max_homopolymer_run",
                "input_order",
            ],
            ascending=[False, False, True, True, True, True, True],
        ).reset_index(drop=True)
    return df.sort_values(
        ["developability_penalty", "g4_motif_count", "max_homopolymer_run", "candidate_length", "input_order"],
        ascending=[True, True, True, True, True],
    ).reset_index(drop=True)


def _generator_confidence_scores_for_site(
    generator: AptamerGenerator | None,
    site: dict[str, Any],
    candidates: list[str],
    candidate_batch_size: int,
) -> dict[str, dict[str, Any]]:
    if generator is None or not candidates:
        return {}
    site_emb, site_mask = generator.encode_site(site["graph"], return_mask=True)
    scores = generator.score_sequences(
        site_emb=site_emb,
        sequences=candidates,
        site_mask=site_mask,
        batch_size=candidate_batch_size,
    )
    return {str(row["sequence"]): dict(row) for row in scores}


def _generator_confidence_scores_all_sites(
    generator: AptamerGenerator | None,
    sites: list[dict[str, Any]],
    candidates: list[str],
    candidate_batch_size: int,
) -> dict[str, dict[str, Any]]:
    if generator is None or not sites or not candidates:
        return {}
    per_site: list[tuple[str, dict[str, dict[str, Any]]]] = []
    for site in sites:
        per_site.append(
            (
                str(site["site_id"]),
                _generator_confidence_scores_for_site(generator, site, candidates, candidate_batch_size),
            )
        )
    out: dict[str, dict[str, Any]] = {}
    for seq in candidates:
        seq = _clean_dna(seq)
        vals = [float(scores[seq]["generator_mean_log_prob"]) for _site_id, scores in per_site if seq in scores]
        ppls = [float(scores[seq]["generator_perplexity"]) for _site_id, scores in per_site if seq in scores]
        if not vals:
            continue
        mean_lp = sum(vals) / float(len(vals))
        min_lp = min(vals)
        out[seq] = {
            "generator_mean_log_prob": mean_lp,
            "generator_min_site_mean_log_prob": min_lp,
            "generator_all_site_confidence": 0.7 * min_lp + 0.3 * mean_lp,
            "generator_rank_log_prob": 0.7 * min_lp + 0.3 * mean_lp,
            "generator_perplexity": sum(ppls) / float(len(ppls)) if ppls else float("nan"),
            "generator_scored_site_count": int(len(vals)),
        }
        out[seq]["generator_log_prob"] = out[seq]["generator_all_site_confidence"]
        out[seq]["generator_nll_per_token"] = -float(out[seq]["generator_mean_log_prob"])
    return out


def _generator_confidence_summary(row: pd.Series) -> dict[str, float]:
    out: dict[str, float] = {}
    for col in (
        "generator_mean_log_prob",
        "generator_min_site_mean_log_prob",
        "generator_all_site_confidence",
        "generator_nll_per_token",
        "generator_perplexity",
        "generator_scored_site_count",
    ):
        if col in row and pd.notna(row[col]):
            out[f"top_{col}"] = float(row[col])
    return out


def _rank_single_site_candidates(
    predictor: AptamerPredictor,
    target_site: dict[str, Any],
    off_target_sites: list[dict[str, Any]],
    candidates: list[str],
    candidate_batch_size: int,
    developability_weight: float = 0.0,
    gc_soft_min: float = 0.35,
    gc_soft_max: float = 0.75,
    max_homopolymer: int = 5,
) -> pd.DataFrame:
    results = predictor.predict(target_site["graph"], candidates, batch_size=candidate_batch_size)
    df = pd.DataFrame(results)
    if df.empty:
        return pd.DataFrame(columns=["sequence", "compatibility_score", "kd_proxy"])
    target_chain_id = str(target_site.get("dna_chain_id", "") or "")
    filtered_off_target_sites = []
    for off_site in off_target_sites:
        off_chain_id = str(off_site.get("dna_chain_id", "") or "")
        if target_chain_id and off_chain_id and off_chain_id == target_chain_id:
            continue
        filtered_off_target_sites.append(off_site)
    off_target_max = {str(seq): 0.0 for seq in candidates}
    for off_site in filtered_off_target_sites:
        off_rows = predictor.predict(off_site["graph"], candidates, batch_size=candidate_batch_size)
        for row in off_rows:
            seq = str(row.get("sequence", ""))
            compat = float(row.get("compatibility_score", 0.0))
            if seq:
                off_target_max[seq] = max(off_target_max.get(seq, 0.0), compat)
    df["candidate_length"] = df["sequence"].astype(str).map(len)
    dev_rows = [
        _sequence_developability(
            str(seq),
            gc_soft_min=gc_soft_min,
            gc_soft_max=gc_soft_max,
            max_homopolymer=max_homopolymer,
        )
        for seq in df["sequence"].astype(str).tolist()
    ]
    df["gc_fraction"] = [float(r["gc_fraction"]) for r in dev_rows]
    df["max_homopolymer_run"] = [float(r["max_homopolymer_run"]) for r in dev_rows]
    df["g4_motif_count"] = [float(r["g4_motif_count"]) for r in dev_rows]
    df["developability_penalty"] = [float(r["developability_penalty"]) for r in dev_rows]
    df["offtarget_max_compatibility"] = df["sequence"].astype(str).map(lambda s: float(off_target_max.get(s, 0.0)))
    spec_rows = [
        compute_specificity_scores(
            compatibility_score=float(row["compatibility_score"]),
            kd_proxy=float(row["kd_proxy"]),
            offtarget_max_compatibility=float(row["offtarget_max_compatibility"]),
        )
        for _, row in df.iterrows()
    ]
    df["specificity_margin"] = [float(r["specificity_margin"]) for r in spec_rows]
    df["ranking_score"] = [float(r["ranking_score"]) for r in spec_rows]
    sort_cols = ["compatibility_score", "kd_proxy", "candidate_length"]
    ascending = [False, True, True]
    if filtered_off_target_sites and float(developability_weight) > 0.0:
        base_rank_col = "ranking_score"
        df["final_ranking_score"] = df[base_rank_col] - float(developability_weight) * df["developability_penalty"]
        sort_cols = ["final_ranking_score", "ranking_score", "specificity_margin"] + sort_cols
        ascending = [False, False, False] + ascending
    elif filtered_off_target_sites:
        sort_cols = ["ranking_score", "specificity_margin"] + sort_cols
        ascending = [False, False] + ascending
    elif float(developability_weight) > 0.0:
        base_rank_col = "compatibility_score"
        df["final_ranking_score"] = df[base_rank_col] - float(developability_weight) * df["developability_penalty"]
        sort_cols = ["final_ranking_score"] + sort_cols
        ascending = [False] + ascending
    else:
        sort_cols = ["compatibility_score", "kd_proxy", "candidate_length"]
        ascending = [False, True, True]
    df = df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)
    return df


def run_design(
    checkpoint_path: Path,
    complex_path: Path,
    pure_path: Path,
    output_dir: Path,
    metadata_path: Path,
    generator_ckpt: Path | None = None,
    candidate_mode: str = "generator_only",
    ranking_mode: str = "scorer",
    candidate_batch_size: int = 128,
    max_mutants_per_seed: int = 64,
    num_generated_candidates: int = 256,
    top_k: int = 25,
    esm_backend: str = "none",
    esm_model_name: str = "esm2_t30_150M_UR50D",
    esm_device: str = "cpu",
    esm2_target_dim: int = 64,
    strict_physics: bool = False,
    apbs_exe: str = str(Path(__file__).resolve().parents[2] / "third_party/APBS-3.0.0_Windows/bin/apbs.exe"),
    site_scope: str = "single",
    target_min_len: int = 15,
    target_max_len: int = 80,
    developability_weight: float = 0.0,
    developability_gc_min: float = 0.35,
    developability_gc_max: float = 0.75,
    max_homopolymer_run: int = 5,
    generator_length_step: int = 5,
    seed: int = 42,
    device: str = "auto",
    residue_keys: str | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    _ui_step("Initializing Models")
    _dbg(f"Initializing predictor from checkpoint: {checkpoint_path}")
    predictor = AptamerPredictor(checkpoint_path, device=device)
    _dbg(f"Predictor ready on device={predictor.device}")
    candidate_mode = str(candidate_mode).strip().lower()
    ranking_mode = str(ranking_mode).strip().lower()
    site_scope = str(site_scope).strip().lower()
    if candidate_mode not in {"generator_only", "library_mutation"}:
        raise ValueError(f"Unsupported candidate_mode: {candidate_mode}")
    if ranking_mode not in {"scorer", "unscored"}:
        raise ValueError(f"Unsupported ranking_mode: {ranking_mode}")
    if site_scope not in {"single", "all"}:
        raise ValueError(f"Unsupported site_scope: {site_scope}")
    generator = AptamerGenerator(generator_ckpt, scorer_checkpoint_path=checkpoint_path, device=device) if generator_ckpt else None
    if candidate_mode == "generator_only":
        if generator is None:
            raise ValueError(
                "generator_only mode requires --generator_ckpt. "
                "No generator checkpoint was provided."
            )
        _dbg(f"Generator-only mode enabled from checkpoint: {generator_ckpt}")
    else:
        if generator is not None:
            _dbg(f"Generator checkpoint provided but candidate_mode=library_mutation; generator will not be used: {generator_ckpt}")
        _dbg("Library mutation mode enabled")

    _ui_step("Building Protein Graphs")
    sites = _build_site_graphs(
        complex_path=complex_path,
        pure_path=pure_path,
        runtime_root=output_dir,
        esm_backend=esm_backend,
        esm_model_name=esm_model_name,
        esm_device=esm_device,
        esm2_target_dim=esm2_target_dim,
        strict_physics=strict_physics,
        apbs_exe=apbs_exe,
        seed=seed,
        residue_keys=residue_keys,
    )
    if not sites:
        raise RuntimeError("No site graphs could be built from the provided complex/pure protein pair.")
    dna_chain_ids = sorted({str(site.get("dna_chain_id", "")) for site in sites if str(site.get("dna_chain_id", ""))})
    length_targets = _length_sweep_targets(target_min_len=target_min_len, target_max_len=target_max_len, step=generator_length_step)

    if site_scope == "all":
        _dbg(f"All-site mode enabled across {len(sites)} sites.")
        all_site_dir = output_dir / "ALL_SITES"
        all_site_dir.mkdir(parents=True, exist_ok=True)
        per_site_generation_summary: list[dict[str, Any]] = []
        combined_candidates: list[str] = []
        for i, site in enumerate(sites):
            _ui_step(f"Generating Aptamers for Site {i+1}/{len(sites)}")
            _dbg(f"Generating base pool from site {site['site_id']} for all-site ranking")
            if candidate_mode == "library_mutation":
                raw_candidates = _load_candidate_library(
                    metadata_path=metadata_path,
                    min_len=max(8, target_min_len),
                    max_len=max(target_min_len, target_max_len),
                    seed_sequences=[],
                    max_mutants_per_seed=max_mutants_per_seed,
                    random_seed=seed + site["site_cluster_index"],
                )
            else:
                assert generator is not None
                raw_candidates = generator.generate_from_site_graph(
                    site_graph=site["graph"],
                    matcher=predictor,
                    num_candidates=num_generated_candidates,
                    diverse=True,
                    target_lengths=length_targets,
                )
            site_candidates, site_fallback = _sanitize_candidate_pool(
                raw_candidates,
                target_min_len=target_min_len,
                target_max_len=target_max_len,
            )
            _ui_progress(i+1, len(sites))
            if not site_candidates:
                raise RuntimeError(f"No candidate sequences built for site {site['site_id']} in all-site mode.")
            combined_candidates.extend(site_candidates)
            per_site_generation_summary.append(
                {
                    "site_id": site["site_id"],
                    "dna_chain_id": site["dna_chain_id"],
                    "raw_candidate_count": int(len(raw_candidates)),
                    "retained_candidate_count": int(len(site_candidates)),
                    "target_min_len": int(target_min_len),
                    "target_max_len": int(target_max_len),
                    "length_filter_fallback": bool(site_fallback),
                }
            )
        deduped_candidates = list(dict.fromkeys(_clean_dna(seq) for seq in combined_candidates if _clean_dna(seq)))
        _dbg(f"All-site candidate pool: raw={len(combined_candidates)} deduped={len(deduped_candidates)}")
        if ranking_mode == "unscored":
            _ui_step("Ranking Candidates (No Scorer)")
            _dbg("Ranking all-site candidate pool with generator confidence; learned DNA scorer is not used")
            generator_scores = {}
            if candidate_mode == "generator_only":
                generator_scores = _generator_confidence_scores_all_sites(
                    generator=generator,
                    sites=sites,
                    candidates=deduped_candidates,
                    candidate_batch_size=candidate_batch_size,
                )
            ranked_all = _rank_unscored_candidates(
                candidates=deduped_candidates,
                developability_gc_min=developability_gc_min,
                developability_gc_max=developability_gc_max,
                max_homopolymer=max_homopolymer_run,
                developability_weight=developability_weight,
                generator_scores=generator_scores,
            )
        else:
            _ui_step("Ranking Candidates (Final Step)")
            ranked_all = _rank_all_site_candidates(
                predictor=predictor,
                sites=sites,
                candidates=deduped_candidates,
                candidate_batch_size=candidate_batch_size,
                target_min_len=target_min_len,
                target_max_len=target_max_len,
                developability_weight=developability_weight,
                gc_soft_min=developability_gc_min,
                gc_soft_max=developability_gc_max,
                max_homopolymer=max_homopolymer_run,
            )
        if ranked_all.empty:
            raise RuntimeError("All-site mode produced an empty ranked candidate table.")
        ranked_all.to_csv(all_site_dir / "ranked_candidates_all_sites.csv", index=False, encoding="utf-8-sig")
        top_rows = ranked_all.head(max(1, int(top_k))).copy()
        top_rows.to_csv(all_site_dir / "top_candidates_all_sites.csv", index=False, encoding="utf-8-sig")
        if ranking_mode == "unscored":
            top_score_summary = {
                "top_unscored_rank_score": float(ranked_all.iloc[0]["unscored_rank_score"]),
                "top_developability_penalty": float(ranked_all.iloc[0]["developability_penalty"]),
                **_generator_confidence_summary(ranked_all.iloc[0]),
            }
        else:
            top_score_summary = {
                "top_all_site_score": float(ranked_all.iloc[0]["all_site_score"]),
                "top_min_compatibility_score": float(ranked_all.iloc[0]["min_compatibility_score"]),
                "top_mean_compatibility_score": float(ranked_all.iloc[0]["mean_compatibility_score"]),
            }
        all_summary = {
            "mode": "all",
            "ranking_mode": ranking_mode,
            "num_sites": int(len(sites)),
            "site_ids": [str(site["site_id"]) for site in sites],
            "target_min_len": int(target_min_len),
            "target_max_len": int(target_max_len),
            "candidate_mode": candidate_mode,
            "raw_candidate_count": int(len(combined_candidates)),
            "deduped_candidate_count": int(len(deduped_candidates)),
            "top_sequence": str(ranked_all.iloc[0]["sequence"]),
            "top_length": int(ranked_all.iloc[0]["candidate_length"]),
            "per_site_generation": per_site_generation_summary,
            **top_score_summary,
        }
        (all_site_dir / "all_site_summary.json").write_text(json.dumps(all_summary, indent=2), encoding="utf-8")
        summary = {
            "checkpoint_path": str(checkpoint_path),
            "generator_ckpt": str(generator_ckpt) if generator_ckpt else "",
            "complex_path": str(complex_path),
            "pure_path": str(pure_path),
            "mode": "all",
            "ranking_mode": ranking_mode,
            "candidate_mode": candidate_mode,
            "target_min_len": int(target_min_len),
            "target_max_len": int(target_max_len),
            "num_detected_dna_chains": len(dna_chain_ids),
            "num_sites_built": len(sites),
            "sites": [
                {
                    "site_id": str(site["site_id"]),
                    "dna_chain_id": str(site["dna_chain_id"]),
                    "pure_contact_residues": str(site["pure_contact_residues"]),
                    "complex_contact_residues": str(site["complex_contact_residues"]),
                }
                for site in sites
            ],
            "all_site_output_dir": str(all_site_dir.resolve()),
            "top_sequence": str(ranked_all.iloc[0]["sequence"]),
            **top_score_summary,
        }
        (output_dir / "design_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _dbg(f"All-site design completed. Top sequence length={int(ranked_all.iloc[0]['candidate_length'])}")
        return summary

    summary_sites = []
    for i, site in enumerate(sites):
        _ui_step(f"Processing Site {i+1}/{len(sites)}: {site['site_id']}")
        _dbg(f"Processing site {site['site_id']}")
        site_dir = output_dir / f"{site['site_id']}"
        site_dir.mkdir(parents=True, exist_ok=True)
        graph_path = site_dir / "site_graph.pt"
        torch.save(site["graph"], graph_path)
        _dbg(f"Saved site graph: {graph_path}")

        min_len = max(1, int(target_min_len))
        max_len = max(min_len, int(target_max_len))
        raw_candidate_count = 0
        length_filtered_count = 0
        length_filter_fallback = False
        if candidate_mode == "library_mutation":
            _dbg(
                f"Building library candidates for {site['site_id']} "
                f"(protein-only length window {min_len}-{max_len})"
            )
            candidates = _load_candidate_library(
                metadata_path=metadata_path,
                min_len=min_len,
                max_len=max_len,
                seed_sequences=[],
                max_mutants_per_seed=max_mutants_per_seed,
                random_seed=seed + site["site_cluster_index"],
            )
            candidate_mode = "library_mutation"
        else:
            _dbg(f"Generating candidates for {site['site_id']} via generator")
            assert generator is not None
            raw_candidates = generator.generate_from_site_graph(
                site_graph=site["graph"],
                matcher=predictor,
                num_candidates=num_generated_candidates,
                diverse=True,
                target_lengths=length_targets,
            )
            raw_candidate_count = len(raw_candidates)
            candidates = [seq for seq in raw_candidates if min_len <= len(seq) <= max_len]
            length_filtered_count = len(candidates)
            if not candidates and raw_candidates:
                length_filter_fallback = True
                _dbg(
                    f"No generator candidates survived protein-only length filter for {site['site_id']} "
                    f"(allowed={min_len}-{max_len}). "
                    f"Falling back to unfiltered generator outputs."
                )
                candidates = raw_candidates
            candidate_mode = "generator_only"
        if not candidates:
            raise RuntimeError(f"No candidate sequences built for site {site['site_id']}")
        _dbg(f"{site['site_id']} candidate count={len(candidates)} mode={candidate_mode}")

        (site_dir / "candidate_pool.json").write_text(
            json.dumps(
                {
                    "count": len(candidates),
                    "mode": candidate_mode,
                    "observed_seed_sequence": "",
                    "target_seed_len": 0,
                    "generator_length_targets": length_targets,
                    "min_len": min_len,
                    "max_len": max_len,
                    "raw_candidate_count": raw_candidate_count,
                    "length_filtered_count": length_filtered_count,
                    "length_filter_fallback": length_filter_fallback,
                    "candidates": candidates,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        if ranking_mode == "unscored":
            _ui_step(f"Ranking Site {i+1}/{len(sites)} (No Scorer)")
            _dbg(f"Ranking {len(candidates)} candidates for {site['site_id']} with generator confidence; learned DNA scorer is not used")
            generator_scores = {}
            if candidate_mode == "generator_only":
                generator_scores = _generator_confidence_scores_for_site(
                    generator=generator,
                    site=site,
                    candidates=candidates,
                    candidate_batch_size=candidate_batch_size,
                )
            df = _rank_unscored_candidates(
                candidates=candidates,
                developability_gc_min=developability_gc_min,
                developability_gc_max=developability_gc_max,
                max_homopolymer=max_homopolymer_run,
                developability_weight=developability_weight,
                generator_scores=generator_scores,
            )
        else:
            _ui_step(f"Scoring Site {i+1}/{len(sites)}")
            _dbg(f"Scoring {len(candidates)} candidates for {site['site_id']} with batch_size={candidate_batch_size}")
            off_target_sites = [other for other in sites if str(other["site_id"]) != str(site["site_id"])]
            _dbg(f"Scoring finished for {site['site_id']}; ranking candidates")
            df = _rank_single_site_candidates(
                predictor=predictor,
                target_site=site,
                off_target_sites=off_target_sites,
                candidates=candidates,
                candidate_batch_size=candidate_batch_size,
                developability_weight=developability_weight,
                gc_soft_min=developability_gc_min,
                gc_soft_max=developability_gc_max,
                max_homopolymer=max_homopolymer_run,
            )
        df.to_csv(site_dir / "ranked_candidates.csv", index=False, encoding="utf-8-sig")
        if ranking_mode == "unscored":
            _dbg(
                f"{site['site_id']} top sequence={str(df.iloc[0]['sequence'])} "
                f"unscored_rank={float(df.iloc[0]['unscored_rank_score']):.4f} "
                f"dev_penalty={float(df.iloc[0]['developability_penalty']):.4f}"
            )
            top_site_scores = {
                "top_unscored_rank_score": float(df.iloc[0]["unscored_rank_score"]),
                "top_developability_penalty": float(df.iloc[0]["developability_penalty"]),
                **_generator_confidence_summary(df.iloc[0]),
            }
        else:
            _dbg(
                f"{site['site_id']} top sequence={str(df.iloc[0]['sequence'])} "
                f"compat={float(df.iloc[0]['compatibility_score']):.4f} "
                f"spec_margin={float(df.iloc[0].get('specificity_margin', 0.0)):.4f} "
                f"kd={float(df.iloc[0]['kd_proxy']):.4f}"
            )
            top_site_scores = {
                "top_compatibility_score": float(df.iloc[0]["compatibility_score"]),
                "top_specificity_margin": float(df.iloc[0].get("specificity_margin", 0.0)),
                "top_ranking_score": float(df.iloc[0].get("ranking_score", float(df.iloc[0]["compatibility_score"]))),
                "top_kd_proxy": float(df.iloc[0]["kd_proxy"]),
            }

        meta = {
            "site_id": site["site_id"],
            "dna_chain_id": site["dna_chain_id"],
            "site_cluster_index": site["site_cluster_index"],
            "observed_seed_sequence": "",
            "target_seed_len": 0,
            "pure_contact_residues": site["pure_contact_residues"],
            "complex_contact_residues": site["complex_contact_residues"],
            "graph_path": str(graph_path.resolve()),
            "candidate_mode": candidate_mode,
            "ranking_mode": ranking_mode,
            "generator_length_targets": [int(x) for x in length_targets],
            "length_filter_min": int(min_len),
            "length_filter_max": int(max_len),
            "raw_candidate_count": int(raw_candidate_count),
            "length_filtered_count": int(length_filtered_count),
            "length_filter_fallback": bool(length_filter_fallback),
            "top_sequence": str(df.iloc[0]["sequence"]),
            "num_candidates": int(len(df)),
            **top_site_scores,
        }
        (site_dir / "site_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary_sites.append(meta)
        _ui_progress(i+1, len(sites))

    summary = {
        "checkpoint_path": str(checkpoint_path),
        "generator_ckpt": str(generator_ckpt) if generator_ckpt else "",
        "complex_path": str(complex_path),
        "pure_path": str(pure_path),
        "ranking_mode": ranking_mode,
        "num_detected_dna_chains": len(dna_chain_ids),
        "num_sites_built": len(summary_sites),
        "sites": summary_sites,
    }
    (output_dir / "design_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _dbg(f"Design run completed. Sites summarized: {len(summary_sites)}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Complex-guided aptamer design pipeline for dual-tower finetune checkpoints.")
    ap.add_argument("--checkpoint_path", required=True)
    ap.add_argument("--complex_path", required=True)
    ap.add_argument("--pure_path", required=True)
    ap.add_argument("--output_dir", default="06_inference/outputs/inference/design_run")
    ap.add_argument("--metadata_path", default="03_training_data/finetune/metadata.parquet")
    ap.add_argument("--generator_ckpt", default="")
    ap.add_argument("--candidate_mode", default="generator_only", choices=["generator_only", "library_mutation"])
    ap.add_argument("--ranking_mode", default="scorer", choices=["scorer", "unscored"])
    ap.add_argument("--site_scope", default="single", choices=["single", "all"])
    ap.add_argument("--candidate_batch_size", type=int, default=128)
    ap.add_argument("--max_mutants_per_seed", type=int, default=64)
    ap.add_argument("--num_generated_candidates", type=int, default=256)
    ap.add_argument("--top_k", type=int, default=25)
    ap.add_argument("--target_min_len", type=int, default=15)
    ap.add_argument("--target_max_len", type=int, default=80)
    ap.add_argument("--developability_weight", type=float, default=0.0)
    ap.add_argument("--developability_gc_min", type=float, default=0.35)
    ap.add_argument("--developability_gc_max", type=float, default=0.75)
    ap.add_argument("--max_homopolymer_run", type=int, default=5)
    ap.add_argument("--generator_length_step", type=int, default=5)
    ap.add_argument("--esm_backend", default="none", choices=["none", "fair_esm", "transformers"])
    ap.add_argument("--esm_model_name", default="esm2_t30_150M_UR50D")
    ap.add_argument("--esm_device", default="cpu")
    ap.add_argument("--esm2_target_dim", type=int, default=64)
    ap.add_argument("--strict_physics", action="store_true")
    ap.add_argument("--apbs_exe", default=str(Path(__file__).resolve().parents[2] / "third_party/APBS-3.0.0_Windows/bin/apbs.exe"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--residue_keys", default="", help="Manual residue list (e.g. 'A:10; A:12') to override complex_path")
    args = ap.parse_args()

    summary = run_design(
        checkpoint_path=Path(args.checkpoint_path),
        complex_path=Path(args.complex_path),
        pure_path=Path(args.pure_path),
        output_dir=Path(args.output_dir),
        metadata_path=Path(args.metadata_path),
        generator_ckpt=Path(args.generator_ckpt) if str(args.generator_ckpt).strip() else None,
        candidate_mode=str(args.candidate_mode),
        ranking_mode=str(args.ranking_mode),
        site_scope=str(args.site_scope),
        candidate_batch_size=int(args.candidate_batch_size),
        max_mutants_per_seed=int(args.max_mutants_per_seed),
        num_generated_candidates=int(args.num_generated_candidates),
        top_k=int(args.top_k),
        target_min_len=int(args.target_min_len),
        target_max_len=int(args.target_max_len),
        developability_weight=float(args.developability_weight),
        developability_gc_min=float(args.developability_gc_min),
        developability_gc_max=float(args.developability_gc_max),
        max_homopolymer_run=int(args.max_homopolymer_run),
        generator_length_step=int(args.generator_length_step),
        esm_backend=str(args.esm_backend),
        esm_model_name=str(args.esm_model_name),
        esm_device=str(args.esm_device),
        esm2_target_dim=int(args.esm2_target_dim),
        strict_physics=bool(args.strict_physics),
        apbs_exe=str(args.apbs_exe),
        seed=int(args.seed),
        device=str(args.device),
        residue_keys=str(args.residue_keys).strip() if args.residue_keys else None,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
