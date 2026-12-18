#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import json
import subprocess
import shutil
import sys
from pathlib import Path

# Stabilize OpenMP runtime conflicts and avoid oversubscription on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.archive.config import load_config  # noqa: E402
from scripts.data_prep.build_lock_feature_dataset import build_dataset  # noqa: E402
from scripts.data_prep.build_pretrain_hard_negatives import build_negatives_by_dna_key  # noqa: E402


def _to_object_list(value):
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return []


def _write_error_log(errors_csv: Path, out_log: Path) -> None:
    if not errors_csv.exists():
        out_log.write_text("", encoding="utf-8")
        return
    df = pd.read_csv(errors_csv)
    if df.empty:
        out_log.write_text("", encoding="utf-8")
        return
    lines: List[str] = []
    for _, r in df.iterrows():
        pdb_id = str(r.get("pdb_id", ""))
        stage = str(r.get("stage", ""))
        chain = str(r.get("chain", ""))
        err = str(r.get("error", ""))
        line = "\t".join([pdb_id, stage, chain, err]).strip()
        lines.append(line)
    out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _merge_negative_lists(
    df_pos: pd.DataFrame,
    df_neg: pd.DataFrame,
) -> pd.DataFrame:
    df_pos = df_pos.copy()
    df_pos["sample_id"] = df_pos["sample_id"].astype(str)

    if df_neg.empty:
        df_pos["negative_sample_ids"] = [[] for _ in range(len(df_pos))]
        return df_pos

    neg_map: Dict[str, List[str]] = {}
    score_map: Dict[str, List[float]] = {}
    has_scores = "negative_binding_score" in df_neg.columns
    for _, row in df_neg.iterrows():
        anchor = str(row.get("anchor_sample_id", ""))
        neg = str(row.get("negative_sample_id", ""))
        if not anchor or not neg:
            continue
        neg_map.setdefault(anchor, []).append(neg)
        if has_scores:
            try:
                score_val = float(row.get("negative_binding_score", np.nan))
            except Exception:
                score_val = float("nan")
            score_map.setdefault(anchor, []).append(score_val)

    df_pos["negative_sample_ids"] = df_pos["sample_id"].map(lambda s: list(neg_map.get(str(s), [])))
    if has_scores:
        df_pos["negative_binding_scores"] = df_pos["sample_id"].map(lambda s: list(score_map.get(str(s), [])))
    return df_pos


def _ensure_empty_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {path}")
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def _positive_ready_flag(work_dir: Path) -> Path:
    return work_dir / "positive_workspace_ready.json"


def _write_positive_ready_flag(work_dir: Path) -> None:
    payload = {
        "positive_samples": str(work_dir / "positive_samples.parquet"),
        "metadata": str(work_dir / "metadata.parquet"),
        "contacts": str(work_dir / "contacts.parquet"),
    }
    _positive_ready_flag(work_dir).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _assert_positive_workspace_ready(work_dir: Path) -> None:
    required = [
        work_dir / "positive_samples.parquet",
        work_dir / "metadata.parquet",
        work_dir / "contacts.parquet",
    ]
    missing = [str(p.name) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Positive workspace incomplete; missing: {', '.join(missing)}")
    flag = _positive_ready_flag(work_dir)
    if not flag.exists():
        _write_positive_ready_flag(work_dir)


def _positive_workspace_exists(work_dir: Path) -> bool:
    required = [
        work_dir / "positive_samples.parquet",
        work_dir / "metadata.parquet",
        work_dir / "contacts.parquet",
    ]
    return all(p.exists() for p in required)


def _merge_shard_workdirs(shard_dirs: List[Path], merged_dir: Path, verbose: bool = True) -> None:
    merged_dir.mkdir(parents=True, exist_ok=True)
    graphs_dst = merged_dir / "graphs"
    graphs_dst.mkdir(parents=True, exist_ok=True)

    pos_frames: List[pd.DataFrame] = []
    meta_frames: List[pd.DataFrame] = []
    contact_frames: List[pd.DataFrame] = []
    err_frames: List[pd.DataFrame] = []
    existing_sample_ids: set[str] = set()
    pos_merged = merged_dir / "positive_samples.parquet"
    meta_merged = merged_dir / "metadata.parquet"
    contacts_merged = merged_dir / "contacts.parquet"
    if pos_merged.exists():
        df_existing = pd.read_parquet(pos_merged)
        if "sample_id" in df_existing.columns:
            existing_sample_ids.update(df_existing["sample_id"].astype(str).tolist())
        pos_frames.append(df_existing)
    if meta_merged.exists():
        meta_frames.append(pd.read_parquet(meta_merged))
    if contacts_merged.exists():
        contact_frames.append(pd.read_parquet(contacts_merged))

    for shard_dir in shard_dirs:
        graphs_src = shard_dir / "graphs"
        if graphs_src.exists():
            for p in graphs_src.glob("*.pt"):
                dst = graphs_dst / p.name
                if dst.exists():
                    continue
                shutil.copy2(p, dst)

        pos_path = shard_dir / "positive_samples.parquet"
        if pos_path.exists():
            df_pos = pd.read_parquet(pos_path)
            if "sample_id" in df_pos.columns and existing_sample_ids:
                df_pos = df_pos[~df_pos["sample_id"].astype(str).isin(existing_sample_ids)]
                existing_sample_ids.update(df_pos["sample_id"].astype(str).tolist())
            pos_frames.append(df_pos)

        meta_path = shard_dir / "metadata.parquet"
        if meta_path.exists():
            meta_frames.append(pd.read_parquet(meta_path))

        contact_path = shard_dir / "contacts.parquet"
        if contact_path.exists():
            contact_frames.append(pd.read_parquet(contact_path))

        err_path = shard_dir / "errors.csv"
        if err_path.exists():
            try:
                err_frames.append(pd.read_csv(err_path))
            except Exception:
                pass

    if pos_frames:
        df_all = pd.concat(pos_frames, ignore_index=True)
        if "sample_id" in df_all.columns:
            df_all = df_all.drop_duplicates(subset=["sample_id"])
        df_all.to_parquet(pos_merged, index=False)

    if meta_frames:
        df_meta = pd.concat(meta_frames, ignore_index=True)
        if "sample_id" in df_meta.columns:
            df_meta = df_meta.drop_duplicates(subset=["sample_id"])
        df_meta.to_parquet(meta_merged, index=False)

    if contact_frames:
        df_contact = pd.concat(contact_frames, ignore_index=True)
        df_contact = df_contact.drop_duplicates()
        df_contact.to_parquet(contacts_merged, index=False)

    if err_frames:
        df_err = pd.concat(err_frames, ignore_index=True)
        df_err.to_csv(merged_dir / "errors.csv", index=False)

    if pos_merged.exists() and meta_merged.exists() and contacts_merged.exists():
        _write_positive_ready_flag(merged_dir)

    if verbose:
        print(f"[OK] Merged shards -> {merged_dir}", flush=True)


def _collect_done_ids_from_shards(output_dir: Path) -> set:
    base = output_dir.parent
    prefix = f"{output_dir.name}_work_shard"
    done = set()
    for shard_dir in sorted(base.glob(f"{prefix}*")):
        ids_path = shard_dir / "progress" / "processed_pdb_ids.txt"
        if ids_path.exists():
            try:
                done.update(
                    {x.strip().upper() for x in ids_path.read_text(encoding="utf-8").splitlines() if x.strip()}
                )
            except Exception:
                continue
    return done


def _run_parallel_shards(args: argparse.Namespace, shard_dirs: List[Path]) -> None:
    processes: List[subprocess.Popen] = []
    for i, shard_dir in enumerate(shard_dirs):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--input_dir",
            str(args.input_dir),
            "--output_dir",
            str(args.output_dir),
            "--work_dir",
            str(shard_dir),
            "--num_shards",
            str(args.parallel_shards),
            "--shard_index",
            str(i),
            "--positives_only",
            "--resume",
        ]
        cmd += ["--max_files", str(args.max_files)]
        cmd += ["--sample_strategy", str(args.sample_strategy)]
        cmd += ["--seed", str(args.seed)]
        cmd += ["--cutoff", str(args.cutoff)]
        cmd += ["--dna_proximity_k", str(args.dna_proximity_k)]
        cmd += ["--esm2_model", str(args.esm2_model)]
        cmd += ["--esm2_device", str(args.esm2_device)]
        if args.esm2_precomputed_dir:
            cmd += ["--esm2_precomputed_dir", str(args.esm2_precomputed_dir)]
        cmd += ["--esm_backend", str(args.esm_backend)]
        cmd += ["--esm2_target_dim", str(args.esm2_target_dim)]
        cmd += ["--apbs_exe", str(args.apbs_exe)]
        if args.cleanup_runtime_physics:
            cmd += ["--cleanup_runtime_physics"]
        cmd += ["--progress_every", str(args.progress_every)]
        cmd += ["--physics_retry_attempts", str(args.physics_retry_attempts)]
        cmd += ["--max_proxy_ratio", str(args.max_proxy_ratio)]
        cmd += ["--memory_cleanup_every", str(args.memory_cleanup_every)]
        cmd += ["--cuda_empty_cache_every", str(args.cuda_empty_cache_every)]
        if args.pdb_id_filter:
            cmd += ["--pdb_id_filter", str(args.pdb_id_filter)]
        if args.pdb_id_filter_file:
            cmd += ["--pdb_id_filter_file", str(args.pdb_id_filter_file)]
        if args.skip_pdb_ids_file:
            cmd += ["--skip_pdb_ids_file", str(args.skip_pdb_ids_file)]
        cmd += ["--large_protein_policy", str(args.large_protein_policy)]
        cmd += ["--max_physics_atoms", str(args.max_physics_atoms)]
        cmd += ["--max_physics_residues", str(args.max_physics_residues)]
        cmd += ["--physics_local_radius", str(args.physics_local_radius)]
        cmd += ["--physics_buffer_radius", str(args.physics_buffer_radius)]
        cmd += ["--physics_min_fragment_len", str(args.physics_min_fragment_len)]
        cmd += ["--physics_min_total_res", str(args.physics_min_total_res)]
        cmd += ["--physics_fragment_pad", str(args.physics_fragment_pad)]
        cmd += ["--max_hard_skip_atoms", str(args.max_hard_skip_atoms)]
        cmd += ["--max_hard_skip_residues", str(args.max_hard_skip_residues)]
        if args.verbose:
            cmd += ["--verbose"]
        else:
            cmd += ["--quiet"]

        processes.append(subprocess.Popen(cmd))

    for p in processes:
        p.wait()
        if p.returncode != 0:
            raise RuntimeError("Parallel shard process failed. Check logs for the failed shard.")


def _merge_shortage_lists(neg_dir: Path, prefix: str) -> tuple[Path, Path]:
    pdb_files = sorted(neg_dir.glob(f"negative_shortage_pdbs_{prefix}*.txt"))
    anchor_files = sorted(neg_dir.glob(f"negative_shortage_anchors_{prefix}*.csv"))
    pdbs = set()
    for p in pdb_files:
        try:
            pdbs.update({x.strip().upper() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()})
        except Exception:
            continue
    pdb_out = neg_dir / "negative_shortage_pdbs.txt"
    pdb_out.write_text("\n".join(sorted(pdbs)) + ("\n" if pdbs else ""), encoding="utf-8")

    anchor_out = neg_dir / "negative_shortage_anchors.csv"
    if anchor_files:
        dfs = []
        for f in anchor_files:
            try:
                dfs.append(pd.read_csv(f))
            except Exception:
                continue
        if dfs:
            df = pd.concat(dfs, ignore_index=True)
            if "anchor_sample_id" in df.columns:
                df["anchor_sample_id"] = df["anchor_sample_id"].astype(str)
                df["num_negatives"] = pd.to_numeric(df["num_negatives"], errors="coerce").fillna(0).astype(int)
                df = df.groupby("anchor_sample_id", as_index=False)["num_negatives"].max()
            df.to_csv(anchor_out, index=False)
        else:
            pd.DataFrame(columns=["anchor_sample_id", "num_negatives"]).to_csv(anchor_out, index=False)
    else:
        pd.DataFrame(columns=["anchor_sample_id", "num_negatives"]).to_csv(anchor_out, index=False)

    return pdb_out, anchor_out


def _merge_negative_pairs(neg_dir: Path) -> Path:
    base = neg_dir / "hard_negative_pairs.parquet"
    # Collect shard files (pattern requires at least one char after '_')
    pair_files = sorted(p for p in neg_dir.glob("hard_negative_pairs_*.parquet") if p != base)
    if base.exists():
        pair_files.append(base)
    if not pair_files:
        return base
    dfs = [pd.read_parquet(p) for p in pair_files if p.exists()]
    if not dfs:
        return base
    df = pd.concat(dfs, ignore_index=True)
    if {"anchor_sample_id", "negative_sample_id"} <= set(df.columns):
        df = df.drop_duplicates(subset=["anchor_sample_id", "negative_sample_id"])
    else:
        df = df.drop_duplicates()
    df.to_parquet(base, index=False)
    return base


def _build_negative_reports_from_pairs(df_pairs: pd.DataFrame, neg_dir: Path) -> None:
    if df_pairs.empty:
        return
    df = df_pairs.copy()
    df["is_hotspot"] = (df["hard_negative_type"].astype(str) == "adsorption_surface").astype(int)
    df["dna_key"] = df["pdb_id"].astype(str) + "::" + df["anchor_dna_chain"].astype(str)
    g = df.groupby("anchor_sample_id", sort=False)
    df_anchor = g.agg(
        pdb_id=("pdb_id", "first"),
        dna_key=("dna_key", "first"),
        anchor_site_id=("anchor_site_id", "first"),
        num_negatives=("negative_sample_id", "count"),
        num_hotspot_neg=("is_hotspot", "sum"),
        jaccard_min=("jaccard_residue_overlap", "min"),
        jaccard_mean=("jaccard_residue_overlap", "mean"),
        jaccard_max=("jaccard_residue_overlap", "max"),
        score_min=("negative_binding_score", "min"),
        score_mean=("negative_binding_score", "mean"),
        score_max=("negative_binding_score", "max"),
    ).reset_index()
    df_anchor["num_other_dna_neg"] = (df_anchor["num_negatives"] - df_anchor["num_hotspot_neg"]).astype(int)
    df_anchor.to_parquet(neg_dir / "negative_pairing_by_anchor.parquet", index=False)
    df_anchor.to_csv(neg_dir / "negative_pairing_by_anchor.csv", index=False)
    df_pdb = (
        df_anchor.groupby("pdb_id", as_index=False)
        .agg(
            anchors_with_neg=("anchor_sample_id", "nunique"),
            mean_negatives=("num_negatives", "mean"),
            mean_hotspot_neg=("num_hotspot_neg", "mean"),
            mean_other_dna_neg=("num_other_dna_neg", "mean"),
            mean_jaccard=("jaccard_mean", "mean"),
            mean_score=("score_mean", "mean"),
        )
        .copy()
    )
    df_pdb.to_csv(neg_dir / "negative_pairing_by_pdb.csv", index=False)


def _run_parallel_negatives(
    args: argparse.Namespace,
    mode: str,
    suffix_prefix: str,
    shortage_pdbs: str = "",
    shortage_anchors: str = "",
) -> None:
    processes: List[subprocess.Popen] = []
    for i in range(int(args.parallel_shards)):
        suffix = f"{suffix_prefix}{i}"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--input_dir",
            str(args.input_dir),
            "--output_dir",
            str(args.output_dir),
            "--negatives_only",
            "--negatives_mode",
            str(mode),
            "--negatives_output_suffix",
            str(suffix),
            "--num_shards",
            str(args.parallel_shards),
            "--shard_index",
            str(i),
            "--parallel_shards",
            "0",
        ]
        if args.work_dir:
            cmd += ["--work_dir", str(args.work_dir)]
        cmd += ["--max_neg_per_anchor", str(args.max_neg_per_anchor)]
        cmd += ["--min_neg_per_anchor", str(args.min_neg_per_anchor)]
        cmd += ["--max_jaccard_overlap", str(args.max_jaccard_overlap)]
        cmd += ["--hotspot_topk", str(args.hotspot_topk)]
        cmd += ["--hotspot_seed_radius", str(args.hotspot_seed_radius)]
        cmd += ["--memory_cleanup_every", str(args.memory_cleanup_every)]
        if shortage_pdbs:
            cmd += ["--negatives_shortage_pdbs", shortage_pdbs]
        if shortage_anchors:
            cmd += ["--negatives_shortage_anchors", shortage_anchors]
        if args.verbose:
            cmd += ["--verbose"]
        else:
            cmd += ["--quiet"]
        processes.append(subprocess.Popen(cmd))

    for p in processes:
        p.wait()
        if p.returncode != 0:
            raise RuntimeError("Parallel negatives process failed. Check logs for the failed shard.")


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-end pretrain data pipeline (positive + negatives).")
    ap.add_argument("--input_dir", default=None, help="Raw CIF directory or dataset name from configs/archive.toml.")
    ap.add_argument("--output_dir", default="03_training_data/pretrain", help="Final clean output directory.")
    ap.add_argument("--work_dir", default="", help="Intermediate work directory (optional).")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing output_dir.")
    ap.add_argument("--finalize_only", action="store_true", help="Skip compute; finalize from existing work_dir.")
    ap.add_argument("--negatives_only", action="store_true", help="Skip positives; build negatives from existing work_dir.")
    ap.add_argument("--positives_only", action="store_true", help="Only build positives into work_dir.")
    ap.add_argument(
        "--negatives_mode",
        choices=["all", "pass1", "hotspot_only", "pass2"],
        default="all",
        help="Negatives pipeline mode.",
    )
    ap.add_argument("--negatives_output_suffix", default="", help="Suffix for negative outputs (shard-safe).")
    ap.add_argument("--negatives_shortage_pdbs", default="", help="Path to shortage PDB list (pass2/hotspot_only).")
    ap.add_argument(
        "--negatives_shortage_anchors",
        default="",
        help="Path to shortage anchors CSV (pass2).",
    )
    ap.add_argument("--parallel_shards", type=int, default=0, help="Run N shards in parallel, then merge.")
    ap.add_argument(
        "--resume_any_shards",
        action="store_true",
        help="Resume with a different shard count by skipping PDBs already processed in previous shard runs.",
    )
    ap.add_argument("--skip_pdb_ids_file", default="", help="Path to file with PDB IDs to skip.")
    ap.add_argument(
        "--skip_physics_failures",
        action="store_true",
        help="Treat apbs_failed/pocket_failed as fatal and skip on resume.",
    )
    ap.add_argument("--large_protein_policy", choices=["full", "local", "skip"], default="local")
    ap.add_argument("--max_physics_atoms", type=int, default=70000)
    ap.add_argument("--max_physics_residues", type=int, default=6000)
    ap.add_argument("--physics_local_radius", type=float, default=15.0)
    ap.add_argument("--physics_buffer_radius", type=float, default=5.0)
    ap.add_argument("--physics_min_fragment_len", type=int, default=8)
    ap.add_argument("--physics_min_total_res", type=int, default=50)
    ap.add_argument("--physics_fragment_pad", type=int, default=3)
    ap.add_argument("--max_hard_skip_atoms", type=int, default=120000)
    ap.add_argument("--max_hard_skip_residues", type=int, default=10000)

    # Positive (lock) extraction
    ap.add_argument("--max_files", type=int, default=0)
    ap.add_argument("--sample_strategy", choices=["first", "random"], default="first")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cutoff", type=float, default=5.0)
    ap.add_argument("--dna_proximity_k", type=int, default=12)
    ap.add_argument("--esm2_model", default="facebook/esm2_t30_150M_UR50D")
    ap.add_argument("--esm2_device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--esm2_precomputed_dir", default="")
    ap.add_argument("--esm_backend", default="fair_esm", choices=["precomputed", "fair_esm", "transformers"])
    ap.add_argument("--esm2_target_dim", type=int, default=64)
    ap.add_argument(
        "--apbs_exe",
        default=str(Path(__file__).resolve().parents[2] / "third_party/APBS-3.0.0_Windows/bin/apbs.exe"),
    )
    ap.add_argument("--cleanup_runtime_physics", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--progress_every", type=int, default=25)
    ap.add_argument("--physics_retry_attempts", type=int, default=2)
    ap.add_argument("--max_proxy_ratio", type=float, default=0.0)
    ap.add_argument("--memory_cleanup_every", type=int, default=20)
    ap.add_argument("--cuda_empty_cache_every", type=int, default=20)
    ap.add_argument("--pdb_id_filter", default="", help="Comma-separated PDB IDs to process (optional).")
    ap.add_argument("--pdb_id_filter_file", default="", help="File with PDB IDs (one per line) to process.")

    # Negatives
    ap.add_argument("--max_neg_per_anchor", type=int, default=10)
    ap.add_argument("--min_neg_per_anchor", type=int, default=10)
    ap.add_argument("--max_jaccard_overlap", type=float, default=0.3)
    ap.add_argument("--hotspot_topk", type=int, default=4)
    ap.add_argument("--hotspot_seed_radius", type=float, default=10.0)
    ap.add_argument("--keep_work_dir", action="store_true", help="Keep intermediate work directory.")
    ap.add_argument("--verbose", action="store_true", help="Enable detailed progress logs.")
    ap.add_argument("--quiet", dest="verbose", action="store_false", help="Disable detailed progress logs.")
    ap.set_defaults(verbose=True)
    args = ap.parse_args()

    input_dir = args.input_dir = load_config().pipeline_input("lock_features", args.input_dir)
    output_dir = Path(args.output_dir)
    work_dir = Path(args.work_dir) if args.work_dir else output_dir.parent / f"{output_dir.name}_work"
    if args.verbose:
        print("==== Start Positive ====", flush=True)
    if (
        not args.resume
        and not args.finalize_only
        and not args.negatives_only
        and not args.positives_only
        and int(args.parallel_shards) <= 1
    ):
        _ensure_empty_dir(output_dir, overwrite=bool(args.overwrite))
    if work_dir.exists():
        if not (
            args.keep_work_dir
            or args.resume
            or args.finalize_only
            or args.negatives_only
            or args.positives_only
            or int(args.parallel_shards) > 1
        ):
            shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    if args.resume_any_shards:
        done_ids = _collect_done_ids_from_shards(output_dir)
        if done_ids:
            skip_path = work_dir / "skip_pdb_ids.txt"
            with skip_path.open("w", encoding="utf-8") as f:
                for pid in sorted(done_ids):
                    f.write(f"{pid}\n")
            args.skip_pdb_ids_file = str(skip_path)

    pdb_filter = [x.strip() for x in str(args.pdb_id_filter).split(",") if x.strip()] if args.pdb_id_filter else None
    if args.pdb_id_filter_file:
        try:
            file_ids = [
                x.strip()
                for x in Path(args.pdb_id_filter_file).read_text(encoding="utf-8").splitlines()
                if x.strip()
            ]
        except Exception:
            file_ids = []
        if file_ids:
            pdb_filter = file_ids
    skip_ids = None
    if args.skip_pdb_ids_file:
        try:
            skip_ids = {
                x.strip().upper()
                for x in Path(args.skip_pdb_ids_file).read_text(encoding="utf-8").splitlines()
                if x.strip()
            }
        except Exception:
            skip_ids = None

    neg_dir = work_dir / "negatives"
    if int(args.parallel_shards) > 1 and not (args.finalize_only or args.negatives_only):
        if args.verbose:
            print(f"==== Parallel shard mode: {args.parallel_shards} ====", flush=True)
        shard_dirs = [
            output_dir.parent / f"{output_dir.name}_work_shard{i}"
            for i in range(int(args.parallel_shards))
        ]
        _run_parallel_shards(args, shard_dirs)
        _merge_shard_workdirs(shard_dirs, work_dir, verbose=bool(args.verbose))
        if args.positives_only:
            allow_empty_positive = (
                int(args.max_files) > 0
                or bool(pdb_filter)
                or bool(args.pdb_id_filter_file)
            )
            if _positive_workspace_exists(work_dir):
                _assert_positive_workspace_ready(work_dir)
            elif allow_empty_positive:
                if args.verbose:
                    print("WARN!! No merged positive workspace produced for this filtered run.", flush=True)
            else:
                _assert_positive_workspace_ready(work_dir)
            if args.verbose:
                print("==== Finish Positives Only ====", flush=True)
            return
        # Skip positives in this parent process; move to negatives + finalize.
        args.negatives_only = True
    if not args.finalize_only and not args.negatives_only:
        # Step 1: positive samples only
        build_dataset(
            input_dir=input_dir,
            output_dir=work_dir,
            dataset_type="pretrain_v2",
            max_files=args.max_files,
            sample_strategy=args.sample_strategy,
            seed=args.seed,
            cutoff=args.cutoff,
            esm2_model=args.esm2_model,
            esm2_device=args.esm2_device,
            esm_fusion_mode="separate",
            esm2_precomputed_dir=Path(args.esm2_precomputed_dir) if args.esm2_precomputed_dir else None,
            esm_backend=args.esm_backend,
            esm2_target_dim=args.esm2_target_dim,
            strict_physics=True,
            use_physics_tools=True,
            apbs_exe=args.apbs_exe,
            cleanup_runtime_physics=args.cleanup_runtime_physics,
            resume=args.resume,
            skip_pdb_ids=skip_ids,
            skip_physics_failures=args.skip_physics_failures,
            num_shards=args.num_shards,
            shard_index=args.shard_index,
            enable_blind_hotspot=False,
            blind_hotspot_topk=0,
            blind_hotspot_seed_radius=args.hotspot_seed_radius,
            progress_every=args.progress_every,
            physics_retry_attempts=args.physics_retry_attempts,
            allow_proxy_on_physics_failure=False,
            max_proxy_ratio=args.max_proxy_ratio,
            memory_cleanup_every=args.memory_cleanup_every,
            cuda_empty_cache_every=args.cuda_empty_cache_every,
            dna_proximity_k=args.dna_proximity_k,
            output_mode="positive_only",
            pdb_id_filter=pdb_filter,
            no_fallbacks=True,
            verbose=args.verbose,
            large_protein_policy=args.large_protein_policy,
            max_physics_atoms=args.max_physics_atoms,
            max_physics_residues=args.max_physics_residues,
            physics_local_radius=args.physics_local_radius,
            physics_buffer_radius=args.physics_buffer_radius,
            physics_min_fragment_len=args.physics_min_fragment_len,
            physics_min_total_res=args.physics_min_total_res,
            physics_fragment_pad=args.physics_fragment_pad,
            max_hard_skip_atoms=args.max_hard_skip_atoms,
            max_hard_skip_residues=args.max_hard_skip_residues,
        )
        allow_empty_positive = (
            int(args.num_shards) > 1
            or int(args.max_files) > 0
            or bool(pdb_filter)
        )
        if _positive_workspace_exists(work_dir):
            _assert_positive_workspace_ready(work_dir)
        elif allow_empty_positive:
            if args.verbose:
                print("WARN!! No positive workspace written for this shard/filter; skipping readiness flag.", flush=True)
        else:
            _assert_positive_workspace_ready(work_dir)
        if args.positives_only:
            if args.verbose:
                print("==== Finish Positives Only ====", flush=True)
            return
    if not args.finalize_only and not args.positives_only:
        if args.verbose:
            print("==== Start Negative ====", flush=True)

        # Step 2: negatives (adsorption fallback enabled)
        _assert_positive_workspace_ready(work_dir)
        pos_path = work_dir / "positive_samples.parquet"
        neg_dir.mkdir(parents=True, exist_ok=True)
        stats = {}
        if args.negatives_only and int(args.parallel_shards) > 1 and str(args.negatives_mode) == "all":
            # Pass1 pairing in parallel
            _run_parallel_negatives(args, mode="pass1", suffix_prefix="pass1_shard")
            pdb_shortage, anchor_shortage = _merge_shortage_lists(neg_dir, "pass1_shard")

            # Hotspot-only in parallel (shard-safe)
            _run_parallel_negatives(
                args,
                mode="hotspot_only",
                suffix_prefix="hotspot_shard",
                shortage_pdbs=str(pdb_shortage),
            )

            # Pass2 pairing in parallel (hotspot refill only)
            _run_parallel_negatives(
                args,
                mode="pass2",
                suffix_prefix="pass2_shard",
                shortage_pdbs=str(pdb_shortage),
                shortage_anchors=str(anchor_shortage),
            )

            # Merge pair shards and rebuild reports
            merged_path = _merge_negative_pairs(neg_dir)
            if merged_path.exists():
                df_neg = pd.read_parquet(merged_path)
                _build_negative_reports_from_pairs(df_neg, neg_dir)
                stats = {"pairs_total": int(len(df_neg))}
                (neg_dir / "hard_negative_report.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        else:
            stats = build_negatives_by_dna_key(
                input_dir=work_dir,
                output_dir=neg_dir,
                max_neg_per_anchor=int(args.max_neg_per_anchor),
                min_neg_per_anchor=int(args.min_neg_per_anchor),
                use_adsorption_fallback=True,
                raw_cif_dir=input_dir,
                python_exe=sys.executable,
                hotspot_topk=int(args.hotspot_topk),
                hotspot_seed_radius=float(args.hotspot_seed_radius),
                verbose=bool(args.verbose),
                max_jaccard_overlap=float(args.max_jaccard_overlap),
                pdb_id_filter=pdb_filter,
                num_shards=int(args.num_shards),
                shard_index=int(args.shard_index),
                negatives_mode=str(args.negatives_mode),
                output_suffix=str(args.negatives_output_suffix),
                shortage_pdbs_path=Path(args.negatives_shortage_pdbs) if args.negatives_shortage_pdbs else None,
                shortage_anchors_path=Path(args.negatives_shortage_anchors) if args.negatives_shortage_anchors else None,
                memory_cleanup_every=int(args.memory_cleanup_every),
            )
        (neg_dir / "neg_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        if args.verbose:
            print("==== Finalizing outputs ====", flush=True)

    if args.negatives_only and str(args.negatives_mode) in {"pass1", "hotspot_only", "pass2"}:
        if args.verbose:
            print("==== Finish Negatives Only (mode) ====", flush=True)
        return

    # Step 3: build final clean outputs
    graphs_src = work_dir / "graphs"
    graphs_dst = output_dir / "graphs"
    if graphs_src.exists():
        if graphs_dst.exists():
            shutil.rmtree(graphs_dst, ignore_errors=True)
        shutil.move(str(graphs_src), str(graphs_dst))

    pos_path = work_dir / "positive_samples.parquet"
    neg_path = neg_dir / "hard_negative_pairs.parquet"
    if not pos_path.exists():
        raise FileNotFoundError("positive_samples.parquet not found in work_dir.")
    df_pos = pd.read_parquet(pos_path)
    df_neg = pd.read_parquet(neg_path) if neg_path.exists() else pd.DataFrame()
    if df_neg.empty and args.verbose:
        print("ERROR !! negative pairs empty; pairs.parquet will have empty negatives", flush=True)
    df_pairs = _merge_negative_lists(df_pos, df_neg)
    df_pairs.to_parquet(output_dir / "pairs.parquet", index=False)
    # Warn if negatives exist but merge produced empty lists — likely a sample_id
    # type mismatch between positive and negative parquets.
    if (not df_neg.empty) and ("negative_sample_ids" in df_pairs.columns):
        sizes = df_pairs["negative_sample_ids"].map(lambda x: len(_to_object_list(x)))
        if int(sizes.sum()) == 0:
            print(
                "WARNING !! negative_sample_ids are all empty despite non-empty hard_negative_pairs. "
                "Check that anchor_sample_id in negatives matches sample_id in positives (e.g. str vs int).",
                flush=True,
            )

    _write_error_log(work_dir / "errors.csv", output_dir / "error.log")

    # Clean up intermediate artifacts if requested
    if not (args.keep_work_dir or args.finalize_only or args.negatives_only):
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
        except Exception:
            pass
    if args.verbose:
        print("==== Output ready: graphs, pairs.parquet, error.log ====", flush=True)

    print(f"[OK] graphs={graphs_dst} pairs={output_dir / 'pairs.parquet'} error={output_dir / 'error.log'}")


if __name__ == "__main__":
    main()
