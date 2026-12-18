#!/usr/bin/env python
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import subprocess
import sys
import time

_BASIC = {"ARG", "LYS", "HIS"}
_AROMATIC = {"PHE", "TYR", "TRP", "HIS"}
_HYDROPHOBIC = {"ALA", "VAL", "LEU", "ILE", "MET", "PRO", "PHE", "TRP", "TYR"}
_ACIDIC = {"ASP", "GLU"}


def _anchor_key(row: pd.Series) -> Tuple[str, str]:
    return str(row["pdb_id"]), str(row["protein_chain"])


def _site_key(row: pd.Series) -> Tuple[str, str, str]:
    return str(row["pdb_id"]), str(row["protein_chain"]), str(row["site_id"])


def _load_residue_sets(df_contacts: pd.DataFrame) -> Dict[str, Set[Tuple[str, int]]]:
    if df_contacts.empty:
        return {}
    df = df_contacts.loc[:, ["sample_id", "protein_chain", "protein_resseq"]].copy()
    df["sample_id"] = df["sample_id"].astype(str)
    df["protein_chain"] = df["protein_chain"].astype(str)
    df["protein_resseq"] = df["protein_resseq"].astype(int)
    grouped = df.drop_duplicates().groupby("sample_id", sort=False)
    return {
        str(sample_id): set(zip(group["protein_chain"].tolist(), group["protein_resseq"].tolist()))
        for sample_id, group in grouped
    }


def _jaccard(a: Set[Tuple[str, int]], b: Set[Tuple[str, int]]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a.intersection(b))
    union = len(a.union(b))
    return float(inter) / float(union) if union else 0.0


def _run_command(cmd: List[str], cwd: Path) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if proc.returncode != 0:
        out = (proc.stdout or "") + ("\n" if proc.stderr else "") + (proc.stderr or "")
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{out}")


def _merge_hotspot_outputs(base_dir: Path, hotspot_dir: Path) -> int:
    meta_p = hotspot_dir / "metadata.parquet"
    contacts_p = hotspot_dir / "contacts.parquet"
    graphs_p = hotspot_dir / "graphs"
    if not meta_p.exists() or not contacts_p.exists() or not graphs_p.exists():
        return 0

    base_meta_p = base_dir / "metadata.parquet"
    base_contacts_p = base_dir / "contacts.parquet"
    base_graphs_p = base_dir / "graphs"
    if not base_meta_p.exists() or not base_contacts_p.exists():
        raise FileNotFoundError("Base dataset missing metadata.parquet or contacts.parquet.")
    base_graphs_p.mkdir(parents=True, exist_ok=True)

    df_base = pd.read_parquet(base_meta_p)
    df_hot = pd.read_parquet(meta_p)
    if df_hot.empty:
        return 0
    if "is_blind_hotspot" in df_hot.columns:
        df_hot = df_hot[df_hot["is_blind_hotspot"].astype(int) == 1].copy()
        if df_hot.empty:
            return 0
    df_base["sample_id"] = df_base["sample_id"].astype(str)
    df_hot["sample_id"] = df_hot["sample_id"].astype(str)
    new_hot = df_hot[~df_hot["sample_id"].isin(set(df_base["sample_id"].tolist()))].copy()
    if new_hot.empty:
        return 0

    df_base = pd.concat([df_base, new_hot], ignore_index=True)
    df_base.to_parquet(base_meta_p, index=False)

    df_c_base = pd.read_parquet(base_contacts_p)
    df_c_hot = pd.read_parquet(contacts_p)
    if not df_c_hot.empty:
        df_c_hot["sample_id"] = df_c_hot["sample_id"].astype(str)
        keep = set(new_hot["sample_id"].astype(str).tolist())
        df_c_hot = df_c_hot[df_c_hot["sample_id"].isin(keep)]
        df_c_base = pd.concat([df_c_base, df_c_hot], ignore_index=True)
        df_c_base.to_parquet(base_contacts_p, index=False)

    copied = 0
    keep = set(new_hot["sample_id"].astype(str).tolist())
    for g in graphs_p.glob("*.pt"):
        if g.stem not in keep:
            continue
        dst = base_graphs_p / g.name
        if dst.exists():
            continue
        try:
            os.link(g, dst)  # type: ignore[name-defined]
        except Exception:
            shutil.copy2(g, dst)
        copied += 1
    return copied


def _ensure_hotspots_for_pdbs(
    pdb_ids: List[str],
    raw_cif_dir: Path,
    dataset_root: Path,
    python_exe: str,
    hotspot_topk: int,
    hotspot_seed_radius: float,
    tmp_suffix: str = "",
) -> int:
    if not pdb_ids:
        return 0
    suffix = str(tmp_suffix).strip()
    tmp_dir_name = f"_hotspot_tmp_{suffix}" if suffix else "_hotspot_tmp"
    tmp_dir = dataset_root / tmp_dir_name
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ids_list = sorted({str(x).upper() for x in pdb_ids})
    ids_file = tmp_dir / "pdb_id_filter.txt"
    ids_file.write_text("\n".join(ids_list) + ("\n" if ids_list else ""), encoding="utf-8")
    print(f"[HOTSPOT] start pdbs={len(ids_list)} tmp={tmp_dir}", flush=True)
    cmd = [
        python_exe,
        str(Path(__file__).with_name("build_lock_feature_dataset.py")),
        "--input_dir",
        str(raw_cif_dir),
        "--output_dir",
        str(tmp_dir),
        "--dataset_type",
        "pretrain_v2",
        "--max_files",
        "0",
        "--enable_blind_hotspot",
        "--blind_hotspot_topk",
        str(int(hotspot_topk)),
        "--blind_hotspot_seed_radius",
        str(float(hotspot_seed_radius)),
        "--output_mode",
        "hotspot_only",
        "--esm_missing_policy",
        "mask",
        "--allow_fallbacks",
        "--pdb_id_filter_file",
        str(ids_file),
        "--resume",
    ]
    try:
        _run_command(cmd, cwd=Path.cwd())
    except RuntimeError as e:
        # Hotspot generation is best-effort; allow failure and continue.
        print(f"ERROR !! hotspot generation failed for {ids_file}: {e}", flush=True)
        rep = tmp_dir / "processing_report.json"
        err = tmp_dir / "errors.csv"
        if rep.exists():
            try:
                print(rep.read_text(encoding="utf-8"), flush=True)
            except Exception:
                pass
        if err.exists():
            try:
                df_err = pd.read_csv(err)
                if not df_err.empty:
                    print(df_err.head(20).to_string(index=False), flush=True)
            except Exception:
                pass
        return 0
    # Serialize merge into shared dataset_root to avoid concurrent writes.
    lock_path = dataset_root / "_hotspot_merge.lock"
    lock_fd = None
    try:
        for _ in range(1200):  # up to ~10 minutes
            try:
                lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                time.sleep(0.5)
        if lock_fd is None:
            raise RuntimeError("hotspot merge lock timeout")
        added = _merge_hotspot_outputs(dataset_root, tmp_dir)
    finally:
        if lock_fd is not None:
            try:
                os.close(lock_fd)
            except Exception:
                pass
            try:
                if lock_path.exists():
                    lock_path.unlink()
            except Exception:
                pass
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return added


def _assign_patch_ids(
    df_meta: pd.DataFrame,
    residue_sets: Dict[str, Set[Tuple[str, int]]],
    overlap_jaccard: float,
) -> Dict[str, str]:
    """
    Cluster site-level samples into coarse patch groups (exosite-like) within
    each (pdb_id, protein_chain), using residue-overlap Jaccard.
    """
    thr = float(max(0.0, min(1.0, overlap_jaccard)))
    out: Dict[str, str] = {}
    for (pdb_id, protein_chain), g in df_meta.groupby(["pdb_id", "protein_chain"], sort=False):
        sids = [str(x) for x in g["sample_id"].astype(str).tolist()]
        if not sids:
            continue
        parent = {sid: sid for sid in sids}
        size = {sid: 1 for sid in sids}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra = find(a)
            rb = find(b)
            if ra == rb:
                return
            if size[ra] < size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            size[ra] += size[rb]

        # Inverted index residue -> site ids, to avoid O(n^2) full comparisons.
        inv: Dict[Tuple[str, int], List[str]] = {}
        rsize: Dict[str, int] = {}
        for sid in sids:
            rs = residue_sets.get(sid, set())
            rsize[sid] = int(len(rs))
            for r in rs:
                inv.setdefault(r, []).append(sid)

        # Shared-residue counts only for potentially overlapping pairs.
        shared: Dict[Tuple[str, str], int] = {}
        for _, lst in inv.items():
            m = len(lst)
            if m <= 1:
                continue
            # Deduplicate local repeats if any.
            uniq = list(dict.fromkeys(lst))
            m = len(uniq)
            for i in range(m):
                a = uniq[i]
                for j in range(i + 1, m):
                    b = uniq[j]
                    lo, hi = (a, b) if a < b else (b, a)
                    k = (lo, hi)
                    shared[k] = shared.get(k, 0) + 1

        for (a, b), inter in shared.items():
            ua = max(0, rsize.get(a, 0))
            ub = max(0, rsize.get(b, 0))
            den = ua + ub - int(inter)
            if den <= 0:
                continue
            j = float(inter) / float(den)
            if j >= thr:
                union(a, b)

        # Root -> local patch index
        roots = {}
        next_idx = 1
        for sid in sids:
            r = find(sid)
            if r not in roots:
                roots[r] = next_idx
                next_idx += 1
            out[sid] = f"{str(pdb_id)}::{str(protein_chain)}::P{roots[r]}"
    return out


def _build_patch_risk_maps(df_meta: pd.DataFrame) -> Tuple[Dict[str, float], Dict[Tuple[str, str], List[Tuple[str, float]]]]:
    """
    Build patch-level off-target risk priors per protein (pdb_id, protein_chain).
    """
    if df_meta.empty:
        return {}, {}
    g = (
        df_meta.groupby(["pdb_id", "protein_chain", "patch_id"], as_index=False)
        .agg(
            patch_risk=("nonspecific_risk", "mean"),
            patch_size=("sample_id", "count"),
        )
        .copy()
    )
    g["patch_risk"] = pd.to_numeric(g["patch_risk"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    patch_risk_map = {str(r["patch_id"]): float(r["patch_risk"]) for _, r in g.iterrows()}
    by_protein: Dict[Tuple[str, str], List[Tuple[str, float]]] = {}
    for (pdb_id, protein_chain), gg in g.groupby(["pdb_id", "protein_chain"], sort=False):
        rows = [(str(r["patch_id"]), float(r["patch_risk"])) for _, r in gg.iterrows()]
        rows = sorted(rows, key=lambda x: x[1], reverse=True)
        by_protein[(str(pdb_id), str(protein_chain))] = rows
    return patch_risk_map, by_protein


def _within_ratio(v1: float, v2: float, tol: float) -> bool:
    base = max(abs(v1), abs(v2), 1e-6)
    return abs(v1 - v2) <= tol * base


def _filter_by_pdb(
    df_meta: pd.DataFrame,
    df_contacts: pd.DataFrame,
    keep_pdbs: Set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not keep_pdbs:
        return df_meta, df_contacts
    df_meta = df_meta[df_meta["pdb_id"].astype(str).str.upper().isin(keep_pdbs)].copy()
    if "pdb_id" in df_contacts.columns:
        df_contacts = df_contacts[df_contacts["pdb_id"].astype(str).str.upper().isin(keep_pdbs)].copy()
    elif "sample_id" in df_contacts.columns:
        keep_ids = set(df_meta["sample_id"].astype(str).tolist())
        df_contacts = df_contacts[df_contacts["sample_id"].astype(str).isin(keep_ids)].copy()
    else:
        raise KeyError("contacts.parquet missing pdb_id and sample_id columns.")
    return df_meta, df_contacts


def _compute_site_risk(df_contacts: pd.DataFrame) -> Dict[str, float]:
    """
    Non-specific adsorption risk proxy from literature:
    cationic + aromatic + hydrophobic patches are more likely to drive off-target DNA binding.
    """
    if df_contacts.empty:
        return {}
    df = df_contacts.copy()
    df["sample_id"] = df["sample_id"].astype(str)
    df["protein_chain"] = df["protein_chain"].astype(str)
    df["protein_resseq"] = df["protein_resseq"].astype(int)
    df["protein_resname"] = df["protein_resname"].astype(str).str.upper()

    uniq = df.loc[:, ["sample_id", "protein_chain", "protein_resseq", "protein_resname"]].drop_duplicates()
    aa_stats = uniq.groupby("sample_id", sort=False)["protein_resname"].agg(
        total="count",
        basic=lambda s: float(s.isin(_BASIC).sum()),
        aromatic=lambda s: float(s.isin(_AROMATIC).sum()),
        hydrophobic=lambda s: float(s.isin(_HYDROPHOBIC).sum()),
        acidic=lambda s: float(s.isin(_ACIDIC).sum()),
    )

    contact_stats = df.groupby("sample_id", sort=False).agg(contact_total=("sample_id", "size"))
    if "dna_atom_type" in df.columns:
        contact_stats["base_ratio"] = (
            df.assign(_base=(df["dna_atom_type"].astype(str) == "base").astype(float))
            .groupby("sample_id", sort=False)["_base"]
            .mean()
        )
    else:
        contact_stats["base_ratio"] = 0.0
    if "hbond_like" in df.columns:
        contact_stats["hbond_like_ratio"] = (
            df.assign(_hb=df["hbond_like"].fillna(0).astype(int).astype(float))
            .groupby("sample_id", sort=False)["_hb"]
            .mean()
        )
    else:
        contact_stats["hbond_like_ratio"] = 0.0

    stats = aa_stats.join(contact_stats, how="outer").fillna(0.0)
    total = stats["total"].replace(0.0, 1.0)
    risk = (
        0.55 * (stats["basic"] / total)
        + 0.20 * stats["hbond_like_ratio"]
        + 0.10 * stats["base_ratio"]
        + 0.10 * (stats["aromatic"] / total)
        + 0.05 * (stats["hydrophobic"] / total)
        - 0.20 * (stats["acidic"] / total)
    )
    risk = risk.clip(0.0, 1.0)
    return {str(idx): float(val) for idx, val in risk.items()}


def _candidate_objective(
    anchor_row: pd.Series,
    cand_row: pd.Series,
    jaccard_overlap: float,
) -> float:
    """
    Lower is better.
    Objective blends mismatch penalty with non-specific adsorption preference.
    """
    size_a = float(anchor_row["interface_residue_count"])
    size_c = float(cand_row["interface_residue_count"])
    cont_a = float(anchor_row["num_contacts"])
    cont_c = float(cand_row["num_contacts"])
    pos_a = float(anchor_row["pos_residue_fraction"])
    pos_c = float(cand_row["pos_residue_fraction"])
    risk_c = float(cand_row["nonspecific_risk"])

    size_pen = abs(size_a - size_c) / max(size_a, 1.0)
    cont_pen = abs(cont_a - cont_c) / max(cont_a, 1.0)
    charge_pen = abs(pos_a - pos_c)
    risk_bonus = 1.0 - risk_c
    return 1.2 * size_pen + 1.0 * cont_pen + 0.8 * charge_pen + 1.5 * jaccard_overlap + 0.6 * risk_bonus


def _adsorption_match_ok(
    anchor_row: pd.Series,
    cand_row: pd.Series,
    *,
    iface_tol: float,
    contact_tol: float,
    patch_tol: float,
    flat_tol: float,
    pos_patch_tol: float,
    hydro_tol: float,
) -> bool:
    if not _within_ratio(float(anchor_row.get("interface_residue_count", 0.0)), float(cand_row.get("interface_residue_count", 0.0)), iface_tol):
        return False
    if not _within_ratio(float(anchor_row.get("num_contacts", 0.0)), float(cand_row.get("num_contacts", 0.0)), contact_tol):
        return False
    if not _within_ratio(float(anchor_row.get("patch_node_count", 0.0)), float(cand_row.get("patch_node_count", 0.0)), patch_tol):
        return False
    if abs(float(anchor_row.get("site_flatness_pca", 0.0)) - float(cand_row.get("site_flatness_pca", 0.0))) > float(flat_tol):
        return False
    if abs(float(anchor_row.get("positive_patch_score", 0.0)) - float(cand_row.get("positive_patch_score", 0.0))) > float(pos_patch_tol):
        return False
    if abs(float(anchor_row.get("hydrophobic_patch_score", 0.0)) - float(cand_row.get("hydrophobic_patch_score", 0.0))) > float(hydro_tol):
        return False
    return True


def _adsorption_match_objective(
    anchor_row: pd.Series,
    cand_row: pd.Series,
    jaccard_overlap: float,
    nb_score: float,
) -> float:
    iface_pen = abs(float(anchor_row.get("interface_residue_count", 0.0)) - float(cand_row.get("interface_residue_count", 0.0))) / max(float(anchor_row.get("interface_residue_count", 1.0)), 1.0)
    contact_pen = abs(float(anchor_row.get("num_contacts", 0.0)) - float(cand_row.get("num_contacts", 0.0))) / max(float(anchor_row.get("num_contacts", 1.0)), 1.0)
    patch_pen = abs(float(anchor_row.get("patch_node_count", 0.0)) - float(cand_row.get("patch_node_count", 0.0))) / max(float(anchor_row.get("patch_node_count", 1.0)), 1.0)
    flat_pen = abs(float(anchor_row.get("site_flatness_pca", 0.0)) - float(cand_row.get("site_flatness_pca", 0.0)))
    pos_patch_pen = abs(float(anchor_row.get("positive_patch_score", 0.0)) - float(cand_row.get("positive_patch_score", 0.0)))
    hydro_pen = abs(float(anchor_row.get("hydrophobic_patch_score", 0.0)) - float(cand_row.get("hydrophobic_patch_score", 0.0)))
    risk_bonus = 1.0 - float(np.clip(nb_score, 0.0, 1.0))
    return (
        1.2 * iface_pen
        + 1.0 * patch_pen
        + 0.8 * contact_pen
        + 0.6 * flat_pen
        + 0.6 * pos_patch_pen
        + 0.4 * hydro_pen
        + 0.8 * jaccard_overlap
        + 0.5 * risk_bonus
    )


def _negative_binding_score(
    anchor_row: pd.Series,
    cand_row: pd.Series,
    jaccard_overlap: float,
) -> Tuple[float, Dict[str, float]]:
    """
    Higher is better (harder negative):
    - electrostatic sink (positive patch)
    - aromatic/hydrophobic surface tendency
    - similar interaction scale to anchor (avoid trivial negatives)
    - soft overlap preference (allow partial overlap, avoid exact duplicate)
    """
    pos_sink = float(np.clip(cand_row.get("pos_residue_fraction", 0.0), 0.0, 1.0))
    aromatic = float(np.clip(cand_row.get("aromatic_residue_fraction", 0.0), 0.0, 1.0))
    hydrophobic_proxy = float(np.clip(1.0 - cand_row.get("polar_residue_fraction", 0.0), 0.0, 1.0))
    flatness = float(np.clip(cand_row.get("site_flatness_pca", 0.0), 0.0, 1.0))
    pos_flat = float(np.clip(cand_row.get("positive_flat_patch_score", pos_sink * flatness), 0.0, 1.0))
    na_motif = float(np.clip(cand_row.get("na_binding_motif_proxy", 0.0), 0.0, 1.0))
    idr_flex = float(np.clip(cand_row.get("idr_flex_proxy", 0.0), 0.0, 1.0))
    risk_meta = float(np.clip(cand_row.get("offtarget_risk_score", cand_row.get("nonspecific_risk", 0.0)), 0.0, 1.0))
    base_contact = float(np.clip(cand_row.get("base_contact_ratio", 0.0), 0.0, 1.0))
    hbond_like = float(np.clip(cand_row.get("hbond_like_ratio", 0.0), 0.0, 1.0))

    anchor_if = float(anchor_row["interface_residue_count"])
    cand_if = float(cand_row["interface_residue_count"])
    anchor_contacts = float(anchor_row["num_contacts"])
    cand_contacts = float(cand_row["num_contacts"])

    size_rel_diff = abs(anchor_if - cand_if) / max(anchor_if, 1.0)
    contact_rel_diff = abs(anchor_contacts - cand_contacts) / max(anchor_contacts, 1.0)
    size_match = float(np.clip(1.0 - size_rel_diff, 0.0, 1.0))
    contact_match = float(np.clip(1.0 - contact_rel_diff, 0.0, 1.0))

    # Soft preference for small-to-moderate overlap (e.g. adjacent off-target patches)
    overlap_prefer_center = 0.20
    overlap_sigma = 0.18
    overlap_soft = float(np.exp(-((jaccard_overlap - overlap_prefer_center) ** 2) / (2.0 * overlap_sigma**2)))

    score = (
        0.22 * pos_sink
        + 0.12 * hbond_like
        + 0.10 * base_contact
        + 0.06 * aromatic
        + 0.04 * hydrophobic_proxy
        + 0.12 * pos_flat
        + 0.12 * na_motif
        + 0.08 * idr_flex
        + 0.08 * risk_meta
        + 0.14 * size_match
        + 0.08 * contact_match
        + 0.04 * overlap_soft
    )
    # Weights intentionally sum to >1.0 for numerical headroom;
    # clip to valid probability range.
    score = float(np.clip(score, 0.0, 1.0))
    components = {
        "score_pos_sink": pos_sink,
        "score_aromatic": aromatic,
        "score_hydrophobic_proxy": hydrophobic_proxy,
        "score_pos_flat": pos_flat,
        "score_na_motif": na_motif,
        "score_idr_flex": idr_flex,
        "score_offtarget_meta": risk_meta,
        "score_base_contact": base_contact,
        "score_hbond_like": hbond_like,
        "score_size_match": size_match,
        "score_contact_match": contact_match,
        "score_overlap_soft": overlap_soft,
    }
    return score, components


def _make_pair_record(
    anchor,
    candidate,
    jaccard: float,
    nb_score: float,
    comp: Dict[str, float],
    hn_type: str,
    *,
    use_patch_risk: bool = False,
) -> dict:
    """Build a single negative-pair record dict.
    Centralises the schema so all call-sites stay in sync.

    Parameters
    ----------
    use_patch_risk : bool
        When True, prefer ``patch_risk`` over ``nonspecific_risk`` for the
        risk columns.  Used in the ``build_hard_negatives`` (legacy) path.
    """
    a_risk = float(anchor.get("patch_risk", anchor.get("nonspecific_risk", 0.0))) if use_patch_risk else float(anchor.get("nonspecific_risk", 0.0))
    c_risk = float(candidate.get("patch_risk", candidate.get("nonspecific_risk", 0.0))) if use_patch_risk else float(candidate.get("nonspecific_risk", 0.0))
    return {
        "anchor_sample_id": str(anchor.get("sample_id", "")),
        "negative_sample_id": str(candidate.get("sample_id", "")),
        "pdb_id": str(anchor["pdb_id"]),
        "protein_chain": str(anchor["protein_chain"]),
        "anchor_dna_chain": str(anchor["dna_chain"]),
        "negative_dna_chain": str(candidate["dna_chain"]),
        "anchor_site_id": str(anchor["site_id"]),
        "negative_site_id": str(candidate["site_id"]),
        "anchor_patch_id": str(anchor.get("patch_id", "")),
        "negative_patch_id": str(candidate.get("patch_id", "")),
        "anchor_patch_risk": round(a_risk, 4),
        "negative_patch_risk": round(c_risk, 4),
        "jaccard_residue_overlap": round(float(jaccard), 4),
        "anchor_interface_residue_count": int(anchor.get("interface_residue_count", 0)),
        "negative_interface_residue_count": int(candidate.get("interface_residue_count", 0)),
        "anchor_num_contacts": int(anchor.get("num_contacts", 0)),
        "negative_num_contacts": int(candidate.get("num_contacts", 0)),
        "anchor_pos_fraction": round(float(anchor.get("pos_residue_fraction", 0.0)), 4),
        "negative_pos_fraction": round(float(candidate.get("pos_residue_fraction", 0.0)), 4),
        "anchor_nonspecific_risk": round(float(anchor.get("nonspecific_risk", 0.0)), 4),
        "negative_nonspecific_risk": round(float(candidate.get("nonspecific_risk", 0.0)), 4),
        "negative_binding_score": round(float(nb_score), 6),
        "score_pos_sink": round(float(comp["score_pos_sink"]), 6),
        "score_aromatic": round(float(comp["score_aromatic"]), 6),
        "score_hydrophobic_proxy": round(float(comp["score_hydrophobic_proxy"]), 6),
        "score_pos_flat": round(float(comp["score_pos_flat"]), 6),
        "score_na_motif": round(float(comp["score_na_motif"]), 6),
        "score_idr_flex": round(float(comp["score_idr_flex"]), 6),
        "score_offtarget_meta": round(float(comp["score_offtarget_meta"]), 6),
        "score_size_match": round(float(comp["score_size_match"]), 6),
        "score_contact_match": round(float(comp["score_contact_match"]), 6),
        "score_overlap_soft": round(float(comp["score_overlap_soft"]), 6),
        "hard_negative_type": hn_type,
    }


def build_negatives_by_dna_key(
    input_dir: Path,
    output_dir: Path,
    max_neg_per_anchor: int,
    min_neg_per_anchor: int = 10,
    use_adsorption_fallback: bool = True,
    raw_cif_dir: Path | None = None,
    python_exe: str = "",
    hotspot_topk: int = 4,
    hotspot_seed_radius: float = 10.0,
    verbose: bool = True,
    max_jaccard_overlap: float = 0.3,
    pdb_id_filter: List[str] | None = None,
    num_shards: int = 1,
    shard_index: int = 0,
    negatives_mode: str = "all",  # all | pass1 | hotspot_only | pass2
    output_suffix: str = "",
    shortage_pdbs_path: Path | None = None,
    shortage_anchors_path: Path | None = None,
    memory_cleanup_every: int = 100,
    adsorption_interface_tol: float = 0.40,
    adsorption_contact_tol: float = 0.50,
    adsorption_patch_tol: float = 0.35,
    adsorption_flat_tol: float = 0.25,
    adsorption_pos_patch_tol: float = 0.20,
    adsorption_hydro_tol: float = 0.20,
) -> Dict[str, float]:
    orig_max = int(max_neg_per_anchor)
    orig_min = int(min_neg_per_anchor)
    if orig_max < orig_min:
        print(
            f"[WARN] max_neg_per_anchor ({orig_max}) < min_neg_per_anchor ({orig_min}); "
            f"clamping max_neg_per_anchor to {orig_min}",
            flush=True,
        )
    max_neg_per_anchor = max(orig_max, orig_min)
    if verbose:
        print("==== Start Negative ====", flush=True)
    meta_path = input_dir / "metadata.parquet"
    contacts_path = input_dir / "contacts.parquet"
    if not meta_path.exists() or not contacts_path.exists():
        raise FileNotFoundError("metadata.parquet or contacts.parquet missing.")

    df_meta = pd.read_parquet(meta_path)
    df_contacts = pd.read_parquet(contacts_path)
    if df_meta.empty:
        raise RuntimeError("Empty metadata.parquet.")

    df_meta = df_meta.copy()
    df_meta["sample_id"] = df_meta["sample_id"].astype(str)
    if "dna_key" not in df_meta.columns:
        df_meta["dna_key"] = df_meta["pdb_id"].astype(str) + "::" + df_meta["dna_chain"].astype(str)
    if "is_blind_hotspot" not in df_meta.columns:
        df_meta["is_blind_hotspot"] = 0

    if pdb_id_filter:
        keep = {str(x).upper() for x in pdb_id_filter}
        df_meta, df_contacts = _filter_by_pdb(df_meta, df_contacts, keep)

    mode = str(negatives_mode).lower().strip() or "all"
    if mode not in {"all", "pass1", "hotspot_only", "pass2"}:
        raise ValueError(f"Invalid negatives_mode: {negatives_mode}")

    num_shards = max(1, int(num_shards))
    shard_index = max(0, int(shard_index))
    if num_shards > 1:
        pdb_ids = sorted({str(x).upper() for x in df_meta["pdb_id"].astype(str).tolist()})
        keep_ids = {pdb_id for i, pdb_id in enumerate(pdb_ids) if i % num_shards == shard_index}
        df_meta, df_contacts = _filter_by_pdb(df_meta, df_contacts, keep_ids)

    residue_sets = _load_residue_sets(df_contacts)
    nonspecific = _compute_site_risk(df_contacts)
    df_meta["nonspecific_risk"] = df_meta["sample_id"].map(nonspecific).fillna(0.0)

    df_pos = df_meta[df_meta["is_blind_hotspot"].astype(int) == 0].copy()
    df_hot = df_meta[df_meta["is_blind_hotspot"].astype(int) == 1].copy()

    pairs = []
    pair_set = set()
    # If running pass2 standalone, preload pass1 pairs to avoid duplicates.
    if mode == "pass2":
        for pat in [
            "hard_negative_pairs_pass1_shard*.parquet",
            "hard_negative_pairs_pass1.parquet",
            "hard_negative_pairs.parquet",
        ]:
            for p in output_dir.glob(pat):
                try:
                    df_prev = pd.read_parquet(p, columns=["anchor_sample_id", "negative_sample_id"])
                    for a_id, n_id in zip(
                        df_prev["anchor_sample_id"].astype(str),
                        df_prev["negative_sample_id"].astype(str),
                    ):
                        pair_set.add((a_id, n_id))
                except Exception:
                    continue
    anchor_neg_counts = {}
    anchor_hotspot_used = set()

    stats = {
        "anchors_total": int(len(df_pos)),
        "anchors_with_negatives": 0,
        "pairs_total": 0,
        "coverage": 0.0,
        "mean_negatives_per_anchor": 0.0,
        "fallback_used": 0,
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = str(output_suffix or "")
    if suffix and not suffix.startswith("_"):
        suffix = "_" + suffix
    shortage_pdbs_file = output_dir / f"negative_shortage_pdbs{suffix}.txt"
    shortage_anchor_file = output_dir / f"negative_shortage_anchors{suffix}.csv"

    # Pass 1: pairing without hotspots
    need_hotspot_pdbs = set()
    anchor_need_hotspot = set()

    if mode in {"pass1", "all"}:
        if verbose:
            print("==== Pass1: Pairing without hotspots ====", flush=True)
        for pdb_idx, (pdb_id, df_pdb) in enumerate(df_pos.groupby("pdb_id", sort=False), start=1):
            if verbose:
                print(f"[3] Pairing Negatives for {pdb_id}", flush=True)
            if int(memory_cleanup_every) > 0 and (pdb_idx % int(memory_cleanup_every) == 0):
                gc.collect()
            for dna_key, anchors in df_pdb.groupby("dna_key", sort=False):
                # Only allow negatives from other DNA chains within the same PDB.
                other_sites = df_pdb[df_pdb["dna_key"].astype(str) != str(dna_key)]
                cand_rows = other_sites.to_dict("records")
                cand_by_id = {str(c["sample_id"]): c for c in cand_rows}
                cand_residue_inv: Dict[Tuple[str, int], List[str]] = {}
                cand_sizes: Dict[str, int] = {}
                for c in cand_rows:
                    c_id = str(c["sample_id"])
                    c_res = residue_sets.get(c_id, set())
                    cand_sizes[c_id] = int(len(c_res))
                    for res_key in c_res:
                        cand_residue_inv.setdefault(res_key, []).append(c_id)
                for _, a in anchors.iterrows():
                    a_id = str(a["sample_id"])
                    a_chain = str(a.get("dna_chain", ""))
                    a_res = residue_sets.get(a_id, set())
                    shared_counts: Dict[str, int] = {}
                    for res_key in a_res:
                        for c_id in cand_residue_inv.get(res_key, []):
                            shared_counts[c_id] = shared_counts.get(c_id, 0) + 1
                    scored = []
                    for c_id, c in cand_by_id.items():
                        if c_id == a_id:
                            continue
                        if a_chain and str(c.get("dna_chain", "")) == a_chain:
                            continue
                        if (a_id, c_id) in pair_set:
                            continue
                        inter = int(shared_counts.get(c_id, 0))
                        c_size = int(cand_sizes.get(c_id, 0))
                        den = int(len(a_res)) + c_size - inter
                        j = (float(inter) / float(den)) if den > 0 else 0.0
                        if j > float(max_jaccard_overlap):
                            continue
                        nb_score, comp = _negative_binding_score(a, c, j)
                        scored.append((nb_score, j, c, comp))
                    scored.sort(key=lambda x: x[0], reverse=True)
                    scored = scored[: int(max_neg_per_anchor)]
                    if scored:
                        for nb_score, j, c, comp in scored:
                            pairs.append(
                                _make_pair_record(
                                    anchor=a,
                                    candidate=c,
                                    jaccard=j,
                                    nb_score=nb_score,
                                    comp=comp,
                                    hn_type="other_dna_site",
                                )
                            )
                            pair_set.add((a_id, str(c["sample_id"])))
                        anchor_neg_counts[a_id] = anchor_neg_counts.get(a_id, 0) + len(scored)
                    else:
                        anchor_neg_counts.setdefault(a_id, 0)

                    if anchor_neg_counts[a_id] < int(min_neg_per_anchor):
                        anchor_need_hotspot.add(a_id)
                        need_hotspot_pdbs.add(str(a["pdb_id"]))

        # Write shortage lists for pass1
        if need_hotspot_pdbs:
            shortage_pdbs_file.write_text("\n".join(sorted(need_hotspot_pdbs)) + "\n", encoding="utf-8")
        else:
            shortage_pdbs_file.write_text("", encoding="utf-8")

        if anchor_need_hotspot:
            rows = []
            for a_id in sorted(anchor_need_hotspot):
                rows.append({
                    "anchor_sample_id": a_id,
                    "num_negatives": int(anchor_neg_counts.get(a_id, 0)),
                })
            pd.DataFrame(rows).to_csv(shortage_anchor_file, index=False)
        else:
            pd.DataFrame(columns=["anchor_sample_id", "num_negatives"]).to_csv(shortage_anchor_file, index=False)

        if mode == "pass1":
            # Finalize pass1 stats and write outputs
            stats["anchors_with_negatives"] = int(len({p["anchor_sample_id"] for p in pairs})) if pairs else 0
            stats["pairs_total"] = int(len(pairs))
            stats["mean_negatives_per_anchor"] = (
                float(len(pairs)) / float(stats["anchors_with_negatives"]) if stats["anchors_with_negatives"] else 0.0
            )
            stats["coverage"] = (
                float(stats["anchors_with_negatives"]) / float(stats["anchors_total"]) if stats["anchors_total"] else 0.0
            )
            stats["fallback_used"] = 0
            output_dir.mkdir(parents=True, exist_ok=True)
            out_parquet = output_dir / f"hard_negative_pairs{suffix}.parquet"
            out_json = output_dir / f"hard_negative_report{suffix}.json"
            df_out = pd.DataFrame(pairs)
            if df_out.empty:
                df_out = pd.DataFrame(columns=[
                    "anchor_sample_id","negative_sample_id","pdb_id","protein_chain","anchor_dna_chain","negative_dna_chain",
                    "anchor_site_id","negative_site_id","anchor_patch_id","negative_patch_id","anchor_patch_risk","negative_patch_risk",
                    "jaccard_residue_overlap","anchor_interface_residue_count","negative_interface_residue_count","anchor_num_contacts",
                    "negative_num_contacts","anchor_pos_fraction","negative_pos_fraction","anchor_nonspecific_risk","negative_nonspecific_risk",
                    "negative_binding_score","score_pos_sink","score_aromatic","score_hydrophobic_proxy","score_pos_flat","score_na_motif",
                    "score_idr_flex","score_offtarget_meta","score_size_match","score_contact_match","score_overlap_soft","hard_negative_type",
                ])
            df_out.to_parquet(out_parquet, index=False)
            out_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
            if verbose:
                print("==== Finish all Negatives (pass1) ====")
            return stats

    if mode == "hotspot_only":
        if shortage_pdbs_path is None:
            shortage_pdbs_path = shortage_pdbs_file
        if not shortage_pdbs_path.exists():
            raise FileNotFoundError("shortage_pdbs_path not found for hotspot_only")
        ids = [x.strip().upper() for x in shortage_pdbs_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        if num_shards > 1:
            keep_ids = {
                pdb_id for i, pdb_id in enumerate(sorted(set(ids))) if i % num_shards == shard_index
            }
            ids = [pid for pid in ids if pid in keep_ids]
        if ids:
            if verbose:
                print(f"==== Hotspot only ({len(ids)} PDB) shard={shard_index}/{num_shards} ====", flush=True)
            if raw_cif_dir is None or not raw_cif_dir.exists():
                raise FileNotFoundError("raw_cif_dir is required for adsorption fallback.")
            python_exe = python_exe or sys.executable
            _ensure_hotspots_for_pdbs(
                pdb_ids=ids,
                raw_cif_dir=raw_cif_dir,
                dataset_root=input_dir,
                python_exe=python_exe,
                hotspot_topk=hotspot_topk,
                hotspot_seed_radius=hotspot_seed_radius,
                tmp_suffix=f"shard{shard_index}",
            )
        else:
            if verbose:
                print("SKIP !! no shortage PDBs for hotspot_only", flush=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_json = output_dir / f"hard_negative_report{suffix}.json"
        out_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        return stats

    # Pass 2: hotspot refill (only shortage PDB/anchors)
    if mode in {"pass2", "all"} and use_adsorption_fallback:
        # Load shortage lists if running pass2-only
        if mode == "pass2":
            if shortage_pdbs_path is None:
                shortage_pdbs_path = output_dir / "negative_shortage_pdbs.txt"
            if shortage_anchors_path is None:
                shortage_anchors_path = output_dir / "negative_shortage_anchors.csv"
            if not shortage_pdbs_path.exists():
                raise FileNotFoundError("shortage_pdbs_path not found for pass2")
            if not shortage_anchors_path.exists():
                raise FileNotFoundError("shortage_anchors_path not found for pass2")
            ids = [x.strip().upper() for x in shortage_pdbs_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            need_hotspot_pdbs = set(ids)
            df_short = pd.read_csv(shortage_anchors_path)
            anchor_need_hotspot = set(df_short["anchor_sample_id"].astype(str).tolist())
            anchor_neg_counts = {str(r["anchor_sample_id"]): int(r["num_negatives"]) for _, r in df_short.iterrows()}

        if need_hotspot_pdbs:
            if mode == "all":
                if verbose:
                    print(f"==== Pass2: Hotspot refill ({len(need_hotspot_pdbs)} PDB) ====", flush=True)
                if raw_cif_dir is None or not raw_cif_dir.exists():
                    raise FileNotFoundError("raw_cif_dir is required for adsorption fallback.")
                python_exe = python_exe or sys.executable
                _ensure_hotspots_for_pdbs(
                    pdb_ids=sorted(need_hotspot_pdbs),
                    raw_cif_dir=raw_cif_dir,
                    dataset_root=input_dir,
                    python_exe=python_exe,
                    hotspot_topk=hotspot_topk,
                    hotspot_seed_radius=hotspot_seed_radius,
                )

            # Reload metadata/contacts once after hotspot precompute.
            df_meta = pd.read_parquet(meta_path)
            df_contacts = pd.read_parquet(contacts_path)
            df_meta["sample_id"] = df_meta["sample_id"].astype(str)
            if "dna_key" not in df_meta.columns:
                df_meta["dna_key"] = df_meta["pdb_id"].astype(str) + "::" + df_meta["dna_chain"].astype(str)
            if "is_blind_hotspot" not in df_meta.columns:
                df_meta["is_blind_hotspot"] = 0
            if pdb_id_filter:
                keep = {str(x).upper() for x in pdb_id_filter}
                df_meta, df_contacts = _filter_by_pdb(df_meta, df_contacts, keep)
            if num_shards > 1:
                pdb_ids = sorted({str(x).upper() for x in df_meta["pdb_id"].astype(str).tolist()})
                keep_ids = {pdb_id for i, pdb_id in enumerate(pdb_ids) if i % num_shards == shard_index}
                df_meta, df_contacts = _filter_by_pdb(df_meta, df_contacts, keep_ids)

            residue_sets = _load_residue_sets(df_contacts)
            nonspecific = _compute_site_risk(df_contacts)
            df_meta["nonspecific_risk"] = df_meta["sample_id"].map(nonspecific).fillna(0.0)
            df_pos = df_meta[df_meta["is_blind_hotspot"].astype(int) == 0].copy()
            df_hot = df_meta[df_meta["is_blind_hotspot"].astype(int) == 1].copy()

            for pdb_idx, (pdb_id, df_pdb) in enumerate(df_pos.groupby("pdb_id", sort=False), start=1):
                if str(pdb_id) not in need_hotspot_pdbs:
                    continue
                if verbose:
                    print(f"[4] Pairing with hotspots for {pdb_id}", flush=True)
                if int(memory_cleanup_every) > 0 and (pdb_idx % int(memory_cleanup_every) == 0):
                    gc.collect()
                hot_pdb = df_hot[df_hot["pdb_id"].astype(str) == str(pdb_id)]
                if hot_pdb.empty:
                    continue
                if "adsorption_seed_score" in hot_pdb.columns:
                    hot_rows = hot_pdb.sort_values(by=["adsorption_seed_score"], ascending=False).to_dict("records")
                else:
                    hot_rows = hot_pdb.to_dict("records")

                for dna_key, anchors in df_pdb.groupby("dna_key", sort=False):
                    for _, a in anchors.iterrows():
                        a_id = str(a["sample_id"])
                        if a_id not in anchor_need_hotspot:
                            continue
                        remaining = int(max_neg_per_anchor) - int(anchor_neg_counts.get(a_id, 0))
                        if remaining <= 0:
                            continue

                        a_res = residue_sets.get(a_id, set())
                        scored = []
                        for c in hot_rows:
                            c_id = str(c["sample_id"])
                            if c_id == a_id:
                                continue
                            if (a_id, c_id) in pair_set:
                                continue
                            c_res = residue_sets.get(c_id, set())
                            j = _jaccard(a_res, c_res)
                            if j > float(max_jaccard_overlap):
                                continue
                            nb_score, comp = _negative_binding_score(a, c, j)
                            if not _adsorption_match_ok(
                                a,
                                c,
                                iface_tol=float(adsorption_interface_tol),
                                contact_tol=float(adsorption_contact_tol),
                                patch_tol=float(adsorption_patch_tol),
                                flat_tol=float(adsorption_flat_tol),
                                pos_patch_tol=float(adsorption_pos_patch_tol),
                                hydro_tol=float(adsorption_hydro_tol),
                            ):
                                continue
                            obj = _adsorption_match_objective(a, c, j, nb_score)
                            scored.append((obj, nb_score, j, c, comp))

                        if not scored:
                            # Best-effort relaxed pass: keep matching on size/contact/patch,
                            # loosen proxy tolerances so shortage anchors still get candidates.
                            for c in hot_rows:
                                c_id = str(c["sample_id"])
                                if c_id == a_id:
                                    continue
                                if (a_id, c_id) in pair_set:
                                    continue
                                c_res = residue_sets.get(c_id, set())
                                j = _jaccard(a_res, c_res)
                                if j > float(max_jaccard_overlap):
                                    continue
                                nb_score, comp = _negative_binding_score(a, c, j)
                                if not _adsorption_match_ok(
                                    a,
                                    c,
                                    iface_tol=min(0.65, float(adsorption_interface_tol) + 0.20),
                                    contact_tol=min(0.75, float(adsorption_contact_tol) + 0.20),
                                    patch_tol=min(0.60, float(adsorption_patch_tol) + 0.20),
                                    flat_tol=float(adsorption_flat_tol) + 0.15,
                                    pos_patch_tol=float(adsorption_pos_patch_tol) + 0.15,
                                    hydro_tol=float(adsorption_hydro_tol) + 0.15,
                                ):
                                    continue
                                obj = _adsorption_match_objective(a, c, j, nb_score)
                                scored.append((obj, nb_score, j, c, comp))

                        scored.sort(key=lambda x: (x[0], -x[1]))
                        scored = scored[: remaining]
                        if not scored:
                            continue
                        for _, nb_score, j, c, comp in scored:
                            pairs.append(
                                _make_pair_record(
                                    anchor=a,
                                    candidate=c,
                                    jaccard=j,
                                    nb_score=nb_score,
                                    comp=comp,
                                    hn_type="adsorption_surface",
                                )
                            )
                            pair_set.add((a_id, str(c["sample_id"])))
                            anchor_hotspot_used.add(a_id)
                        anchor_neg_counts[a_id] = anchor_neg_counts.get(a_id, 0) + len(scored)
        else:
            if verbose:
                print("SKIP !! adsorb surfaces not needed after Pass1", flush=True)

    # Final stats
    stats["anchors_with_negatives"] = int(len({p["anchor_sample_id"] for p in pairs})) if pairs else 0
    stats["pairs_total"] = int(len(pairs))
    stats["mean_negatives_per_anchor"] = (
        float(len(pairs)) / float(stats["anchors_with_negatives"]) if stats["anchors_with_negatives"] else 0.0
    )
    stats["coverage"] = (
        float(stats["anchors_with_negatives"]) / float(stats["anchors_total"]) if stats["anchors_total"] else 0.0
    )
    stats["fallback_used"] = int(len(anchor_hotspot_used))

    # Build anchor-level diagnostics from pairs
    anchor_records = []
    if pairs:
        df_pairs = pd.DataFrame(pairs)
        df_pairs["is_hotspot"] = (df_pairs["hard_negative_type"].astype(str) == "adsorption_surface").astype(int)
        df_pairs["dna_key"] = df_pairs["pdb_id"].astype(str) + "::" + df_pairs["anchor_dna_chain"].astype(str)
        g = df_pairs.groupby("anchor_sample_id", sort=False)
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
        anchor_records = df_anchor.to_dict("records")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = output_dir / f"hard_negative_pairs{suffix}.parquet"
    out_json = output_dir / f"hard_negative_report{suffix}.json"
    df_out = pd.DataFrame(pairs)
    if df_out.empty:
        df_out = pd.DataFrame(
            columns=[
                "anchor_sample_id",
                "negative_sample_id",
                "pdb_id",
                "protein_chain",
                "anchor_dna_chain",
                "negative_dna_chain",
                "anchor_site_id",
                "negative_site_id",
                "anchor_patch_id",
                "negative_patch_id",
                "anchor_patch_risk",
                "negative_patch_risk",
                "jaccard_residue_overlap",
                "anchor_interface_residue_count",
                "negative_interface_residue_count",
                "anchor_num_contacts",
                "negative_num_contacts",
                "anchor_pos_fraction",
                "negative_pos_fraction",
                "anchor_nonspecific_risk",
                "negative_nonspecific_risk",
                "negative_binding_score",
                "score_pos_sink",
                "score_aromatic",
                "score_hydrophobic_proxy",
                "score_pos_flat",
                "score_na_motif",
                "score_idr_flex",
                "score_offtarget_meta",
                "score_size_match",
                "score_contact_match",
                "score_overlap_soft",
                "hard_negative_type",
            ]
        )
    df_out.to_parquet(out_parquet, index=False)
    out_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Extra diagnostics for analysis
    if anchor_records:
        df_anchor = pd.DataFrame(anchor_records)
        df_anchor.to_parquet(output_dir / f"negative_pairing_by_anchor{suffix}.parquet", index=False)
        df_anchor.to_csv(output_dir / f"negative_pairing_by_anchor{suffix}.csv", index=False)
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
        df_pdb.to_csv(output_dir / f"negative_pairing_by_pdb{suffix}.csv", index=False)
    if verbose:
        print("==== Finish all Negatives ====", flush=True)
    return stats


def _dedupe_pairs_anchor_coverage(df_out: pd.DataFrame, key_cols: List[str] | None = None) -> pd.DataFrame:
    """
    Deduplicate unordered pairs while preferring orientations that maximize
    anchors with at least one outgoing negative.
    """
    if df_out.empty:
        return df_out
    work = df_out.copy()
    a = work["anchor_sample_id"].astype(str)
    b = work["negative_sample_id"].astype(str)
    work["_a"] = a
    work["_b"] = b
    work["_unordered_pair"] = a.where(a < b, b) + "||" + b.where(a < b, a)
    key_cols = key_cols or []
    for kc in key_cols:
        if kc not in work.columns:
            work[kc] = ""
        work[kc] = work[kc].astype(str)
    group_cols = ["_unordered_pair"] + key_cols
    work["_orient_score"] = (
        pd.to_numeric(work["anchor_num_contacts"], errors="coerce").fillna(0.0)
        - pd.to_numeric(work["negative_num_contacts"], errors="coerce").fillna(0.0)
    ).astype(float)
    work["_nb"] = pd.to_numeric(work["negative_binding_score"], errors="coerce").fillna(0.0).astype(float)

    groups = []
    for key, g in work.groupby(group_cols, sort=False):
        if isinstance(key, tuple):
            pair_key = str(key[0])
        else:
            pair_key = str(key)
        u, v = pair_key.split("||", 1)
        guv = g[(g["_a"] == u) & (g["_b"] == v)]
        gvu = g[(g["_a"] == v) & (g["_b"] == u)]
        best_uv = guv.sort_values(by=["_orient_score", "_nb"], ascending=[False, False]).head(1) if not guv.empty else None
        best_vu = gvu.sort_values(by=["_orient_score", "_nb"], ascending=[False, False]).head(1) if not gvu.empty else None
        groups.append(
            {
                "key": key,
                "u": u,
                "v": v,
                "best_uv": best_uv,
                "best_vu": best_vu,
                "has_uv": best_uv is not None and (not best_uv.empty),
                "has_vu": best_vu is not None and (not best_vu.empty),
            }
        )

    outdeg: Dict[str, int] = {}
    selected_idx: List[int] = []
    ambi = []
    avail_from: Dict[str, int] = {}

    # Pass 1: fixed-orientation edges.
    for rec in groups:
        has_uv = bool(rec["has_uv"])
        has_vu = bool(rec["has_vu"])
        u = str(rec["u"])
        v = str(rec["v"])
        if has_uv and not has_vu:
            idx = int(rec["best_uv"].index[0])
            selected_idx.append(idx)
            outdeg[u] = outdeg.get(u, 0) + 1
        elif has_vu and not has_uv:
            idx = int(rec["best_vu"].index[0])
            selected_idx.append(idx)
            outdeg[v] = outdeg.get(v, 0) + 1
        elif has_uv and has_vu:
            ambi.append(rec)
            avail_from[u] = avail_from.get(u, 0) + 1
            avail_from[v] = avail_from.get(v, 0) + 1

    # Pass 2: ambiguous edges; prioritize anchors currently uncovered with fewer options.
    def _rarity(rec: dict) -> int:
        u = str(rec["u"])
        v = str(rec["v"])
        return min(avail_from.get(u, 0), avail_from.get(v, 0))

    ambi = sorted(ambi, key=_rarity)
    for rec in ambi:
        u = str(rec["u"])
        v = str(rec["v"])
        uv_score = float(rec["best_uv"]["_nb"].iloc[0]) + 0.05 * float(rec["best_uv"]["_orient_score"].iloc[0])
        vu_score = float(rec["best_vu"]["_nb"].iloc[0]) + 0.05 * float(rec["best_vu"]["_orient_score"].iloc[0])
        u_zero = outdeg.get(u, 0) == 0
        v_zero = outdeg.get(v, 0) == 0
        pick_uv = True
        if u_zero and not v_zero:
            pick_uv = True
        elif v_zero and not u_zero:
            pick_uv = False
        elif u_zero and v_zero:
            # Give direction to the node with fewer remaining opportunities.
            pick_uv = avail_from.get(u, 0) <= avail_from.get(v, 0)
        else:
            pick_uv = uv_score >= vu_score
        if pick_uv:
            idx = int(rec["best_uv"].index[0])
            selected_idx.append(idx)
            outdeg[u] = outdeg.get(u, 0) + 1
        else:
            idx = int(rec["best_vu"].index[0])
            selected_idx.append(idx)
            outdeg[v] = outdeg.get(v, 0) + 1
        avail_from[u] = max(0, avail_from.get(u, 0) - 1)
        avail_from[v] = max(0, avail_from.get(v, 0) - 1)

    out = work.loc[selected_idx].copy()
    out = out.drop(columns=["_a", "_b", "_unordered_pair", "_orient_score", "_nb"], errors="ignore")
    out = out.reset_index(drop=True)
    return out


def _diagnose_anchor_drop_reason(
    a: pd.Series,
    same_pdb: pd.DataFrame,
    residue_sets: Dict[str, Set[Tuple[str, int]]],
    size_tol: float,
    contact_tol: float,
    charge_tol: float,
    jaccard_max: float,
    min_neg_binding_score: float,
) -> Tuple[str, Dict[str, int]]:
    counts = {
        "candidate_total": 0,
        "jaccard_gt_max": 0,
        "size_tol_fail": 0,
        "contact_tol_fail": 0,
        "charge_tol_fail": 0,
        "tier2_risk_floor_fail": 0,
        "neg_score_fail": 0,
        "tier3_jaccard_gt_0.7": 0,
        "tier3_no_best": 0,
        "tier3_score_fail": 0,
        "pass_tier1_like": 0,
        "pass_tier2_like": 0,
    }
    a_id = str(a["sample_id"])
    a_res = residue_sets.get(a_id, set())

    cands = []
    for _, c in same_pdb.iterrows():
        c_id = str(c["sample_id"])
        if c_id == a_id:
            continue
        if c["site_key"] == a["site_key"]:
            continue
        cands.append(c)
    counts["candidate_total"] = int(len(cands))
    if not cands:
        return "no_same_pdb_site", counts

    # Tier1-like diagnostics
    for c in cands:
        c_id = str(c["sample_id"])
        c_res = residue_sets.get(c_id, set())
        j = _jaccard(a_res, c_res)
        if j > jaccard_max:
            counts["jaccard_gt_max"] += 1
            continue
        if not _within_ratio(float(a["interface_residue_count"]), float(c["interface_residue_count"]), size_tol):
            counts["size_tol_fail"] += 1
            continue
        if not _within_ratio(float(a["num_contacts"]), float(c["num_contacts"]), contact_tol):
            counts["contact_tol_fail"] += 1
            continue
        if abs(float(a["pos_residue_fraction"]) - float(c["pos_residue_fraction"])) > charge_tol:
            counts["charge_tol_fail"] += 1
            continue
        nb_score, _ = _negative_binding_score(a, c, j)
        if float(nb_score) < float(min_neg_binding_score):
            counts["neg_score_fail"] += 1
            continue
        counts["pass_tier1_like"] += 1

    # Tier2-like diagnostics
    min_risk_local = max(0.12, float(a.get("nonspecific_risk", 0.0)) - 0.12)
    size_tol2 = min(0.6, size_tol + 0.25)
    contact_tol2 = min(0.75, contact_tol + 0.3)
    charge_tol2 = min(0.45, charge_tol + 0.2)
    for c in cands:
        if float(c.get("nonspecific_risk", 0.0)) < min_risk_local:
            counts["tier2_risk_floor_fail"] += 1
            continue
        c_id = str(c["sample_id"])
        c_res = residue_sets.get(c_id, set())
        j = _jaccard(a_res, c_res)
        if j > jaccard_max:
            continue
        if not _within_ratio(float(a["interface_residue_count"]), float(c["interface_residue_count"]), size_tol2):
            continue
        if not _within_ratio(float(a["num_contacts"]), float(c["num_contacts"]), contact_tol2):
            continue
        if abs(float(a["pos_residue_fraction"]) - float(c["pos_residue_fraction"])) > charge_tol2:
            continue
        nb_score, _ = _negative_binding_score(a, c, j)
        if float(nb_score) < float(min_neg_binding_score):
            continue
        counts["pass_tier2_like"] += 1

    # Tier3-like diagnostics
    best = None
    best_obj = 1e9
    for c in cands:
        c_id = str(c["sample_id"])
        c_res = residue_sets.get(c_id, set())
        j = _jaccard(a_res, c_res)
        if j > 0.7:
            counts["tier3_jaccard_gt_0.7"] += 1
            continue
        obj = _candidate_objective(a, c, j)
        if obj < best_obj:
            best_obj = obj
            best = (c, j)
    if best is None:
        counts["tier3_no_best"] += 1
    else:
        c, j = best
        nb_score, _ = _negative_binding_score(a, c, j)
        if float(nb_score) < float(min_neg_binding_score):
            counts["tier3_score_fail"] += 1

    if counts["pass_tier1_like"] > 0:
        return "post_pair_selection_or_dedupe_drop", counts
    if counts["pass_tier2_like"] > 0:
        return "tier2_candidates_filtered_later", counts
    if counts["tier3_no_best"] > 0:
        return "tier3_no_candidate_after_overlap", counts
    if counts["tier3_score_fail"] > 0:
        return "tier3_score_fail", counts
    if counts["jaccard_gt_max"] >= counts["candidate_total"]:
        return "jaccard_filter_block", counts
    if counts["size_tol_fail"] > 0 or counts["contact_tol_fail"] > 0 or counts["charge_tol_fail"] > 0:
        return "feature_tolerance_block", counts
    if counts["neg_score_fail"] > 0:
        return "neg_score_floor_block", counts
    return "unknown", counts


def build_hard_negatives(
    input_dir: Path,
    output_dir: Path,
    max_anchors: int,
    size_tol: float,
    contact_tol: float,
    charge_tol: float,
    jaccard_max: float,
    max_neg_per_anchor: int,
    use_tier3_decoy: bool,
    min_neg_binding_score: float,
    dedupe_unordered_pairs: bool,
    dedupe_strategy: str,
    dedupe_scope: str,
    patch_overlap_jaccard: float,
    hotspot_quantile: float,
    hotspot_min_risk: float,
) -> Dict[str, float]:
    meta_path = input_dir / "metadata.parquet"
    contacts_path = input_dir / "contacts.parquet"
    if not meta_path.exists() or not contacts_path.exists():
        raise FileNotFoundError(f"Missing metadata/contacts in {input_dir}")

    df_meta = pd.read_parquet(meta_path).copy()
    df_contacts = pd.read_parquet(contacts_path).copy()
    if df_meta.empty or df_contacts.empty:
        raise RuntimeError("Input metadata/contacts is empty.")

    residue_sets = _load_residue_sets(df_contacts)
    risk_map = _compute_site_risk(df_contacts)
    seq_map = {}
    if "sample_id" in df_meta.columns and "dna_sequence" in df_meta.columns:
        seq_map = {
            str(r["sample_id"]): str(r.get("dna_sequence", ""))
            for _, r in df_meta[["sample_id", "dna_sequence"]].iterrows()
        }
    df_meta["anchor_key"] = df_meta.apply(_anchor_key, axis=1)
    df_meta["site_key"] = df_meta.apply(_site_key, axis=1)
    if "offtarget_risk_score" in df_meta.columns:
        df_meta["nonspecific_risk"] = (
            pd.to_numeric(df_meta["offtarget_risk_score"], errors="coerce").fillna(0.0).clip(0.0, 1.0).astype(float)
        )
    else:
        df_meta["nonspecific_risk"] = df_meta["sample_id"].map(risk_map).fillna(0.0).astype(float)
    patch_map = _assign_patch_ids(df_meta, residue_sets, overlap_jaccard=patch_overlap_jaccard)
    df_meta["patch_id"] = df_meta["sample_id"].astype(str).map(patch_map).fillna(
        df_meta["pdb_id"].astype(str) + "::" + df_meta["protein_chain"].astype(str) + "::P0"
    )
    patch_risk_map, patch_risk_by_protein = _build_patch_risk_maps(df_meta)
    df_meta["patch_risk"] = df_meta["patch_id"].astype(str).map(patch_risk_map).fillna(0.0).astype(float)

    if "is_blind_hotspot" in df_meta.columns:
        anchors = df_meta[pd.to_numeric(df_meta["is_blind_hotspot"], errors="coerce").fillna(0).astype(int) == 0].copy()
    else:
        anchors = df_meta
    if max_anchors > 0:
        anchors = anchors.sample(n=min(max_anchors, len(anchors)), random_state=42)

    pairs: List[dict] = []
    stats = {
        "anchors_total": int(len(anchors)),
        "anchors_with_negatives": 0,
        "pairs_total": 0,
        "mean_negatives_per_anchor": 0.0,
        "tier_usage": {},
        "drop_reasons": {},
    }
    anchor_drop_records: List[dict] = []

    # Candidate universe is constrained to SAME PDB to avoid shortcut learning
    # (model can trivially separate positive/negative across proteins).
    by_pdb = {}
    for key, g in df_meta.groupby("pdb_id"):
        by_pdb[str(key)] = g

    for _, a in anchors.iterrows():
        a_id = str(a["sample_id"])
        a_res = residue_sets.get(a_id, set())
        row_pairs = []
        used_tier = "none"

        def scan_candidates(
            candidates: pd.DataFrame,
            hn_type: str,
            size_tol_local: float,
            contact_tol_local: float,
            charge_tol_local: float,
            min_risk_local: float | None,
            allowed_patch_ids: Set[str] | None,
        ) -> None:
            for _, c in candidates.iterrows():
                c_id = str(c["sample_id"])
                if c_id == a_id:
                    continue
                if str(c["pdb_id"]) != str(a["pdb_id"]):
                    continue
                if c["site_key"] == a["site_key"]:
                    continue
                if str(c.get("patch_id", "")) == str(a.get("patch_id", "")):
                    continue
                if allowed_patch_ids is not None and str(c.get("patch_id", "")) not in allowed_patch_ids:
                    continue
                if min_risk_local is not None and float(c["nonspecific_risk"]) < min_risk_local:
                    continue
                c_res = residue_sets.get(c_id, set())
                j = _jaccard(a_res, c_res)
                if j > jaccard_max:
                    continue
                if not _within_ratio(float(a["interface_residue_count"]), float(c["interface_residue_count"]), size_tol_local):
                    continue
                if not _within_ratio(float(a["num_contacts"]), float(c["num_contacts"]), contact_tol_local):
                    continue
                if abs(float(a["pos_residue_fraction"]) - float(c["pos_residue_fraction"])) > charge_tol_local:
                    continue
                nb_score, comp = _negative_binding_score(a, c, j)
                if float(nb_score) < float(min_neg_binding_score):
                    continue
                row_pairs.append(
                    _make_pair_record(
                        anchor=a,
                        candidate=c,
                        jaccard=j,
                        nb_score=nb_score,
                        comp=comp,
                        hn_type=hn_type,
                        use_patch_risk=True,
                    )
                )

        same_pdb = by_pdb.get(str(a["pdb_id"]), pd.DataFrame())
        same_pdb = same_pdb[same_pdb["protein_chain"].astype(str) == str(a["protein_chain"])].copy()
        prot_key = (str(a["pdb_id"]), str(a["protein_chain"]))
        patch_rows = patch_risk_by_protein.get(prot_key, [])
        if patch_rows:
            risks = np.asarray([r for _, r in patch_rows], dtype=np.float32)
            qv = float(np.quantile(risks, float(np.clip(hotspot_quantile, 0.0, 1.0))))
            thr = max(float(hotspot_min_risk), qv)
            hotspot_patch_ids = {pid for pid, rr in patch_rows if float(rr) >= thr}
        else:
            hotspot_patch_ids = set()
        hotspot_patch_ids = {pid for pid in hotspot_patch_ids if pid != str(a.get("patch_id", ""))}
        other_patch_ids = set(same_pdb["patch_id"].astype(str).tolist())
        other_patch_ids.discard(str(a.get("patch_id", "")))

        # Tier 1: strict hotspot patches (whole-protein risk prior)
        if not same_pdb.empty:
            scan_candidates(
                same_pdb,
                "same_pdb_hotspot_strict",
                size_tol_local=size_tol,
                contact_tol_local=contact_tol,
                charge_tol_local=charge_tol,
                min_risk_local=None,
                allowed_patch_ids=hotspot_patch_ids if hotspot_patch_ids else None,
            )
            if row_pairs:
                used_tier = "tier1"

        # Tier 2: hotspot patches, relaxed matching.
        if not row_pairs:
            if not same_pdb.empty:
                scan_candidates(
                    same_pdb,
                    "same_pdb_hotspot_relaxed",
                    size_tol_local=min(0.6, size_tol + 0.25),
                    contact_tol_local=min(0.75, contact_tol + 0.3),
                    charge_tol_local=min(0.45, charge_tol + 0.2),
                    min_risk_local=max(0.12, float(a["nonspecific_risk"]) - 0.12),
                    allowed_patch_ids=hotspot_patch_ids if hotspot_patch_ids else None,
                )
                if row_pairs:
                    used_tier = "tier2"

        # Tier 3: best-effort across all non-anchor patches in same protein.
        if use_tier3_decoy and not row_pairs:
            best = None
            best_obj = 1e9
            for _, c in same_pdb.iterrows():
                c_id = str(c["sample_id"])
                if c_id == a_id:
                    continue
                if c["site_key"] == a["site_key"]:
                    continue
                if str(c.get("patch_id", "")) == str(a.get("patch_id", "")):
                    continue
                if other_patch_ids and str(c.get("patch_id", "")) not in other_patch_ids:
                    continue
                c_res = residue_sets.get(c_id, set())
                j = _jaccard(a_res, c_res)
                # allow partial overlap; forbid near-duplicate site only
                if j > 0.7:
                    continue
                obj = _candidate_objective(a, c, j)
                if obj < best_obj:
                    best_obj = obj
                    best = (c, j)
            if best is not None:
                c, j = best
                nb_score, comp = _negative_binding_score(a, c, j)
                if float(nb_score) >= float(min_neg_binding_score):
                    row_pairs.append(
                        _make_pair_record(
                            anchor=a,
                            candidate=c,
                            jaccard=j,
                            nb_score=nb_score,
                            comp=comp,
                            hn_type="same_pdb_best_effort_decoy",
                            use_patch_risk=True,
                        )
                    )
                    used_tier = "tier3"

        # Optional fallback when tier3 is disabled or all candidates filtered by score.
        if (not use_tier3_decoy) and (not row_pairs):
            stats["tier_usage"]["none"] = int(stats["tier_usage"].get("none", 0)) + 1
            reason, diag = _diagnose_anchor_drop_reason(
                a,
                same_pdb,
                residue_sets,
                size_tol=size_tol,
                contact_tol=contact_tol,
                charge_tol=charge_tol,
                jaccard_max=jaccard_max,
                min_neg_binding_score=min_neg_binding_score,
            )
            stats["drop_reasons"][reason] = int(stats["drop_reasons"].get(reason, 0)) + 1
            rec = {"anchor_sample_id": a_id, "pdb_id": str(a["pdb_id"]), "reason": reason}
            rec.update({k: int(v) for k, v in diag.items()})
            anchor_drop_records.append(rec)
            continue

        if use_tier3_decoy and not row_pairs:
            stats["tier_usage"]["none"] = int(stats["tier_usage"].get("none", 0)) + 1
            reason, diag = _diagnose_anchor_drop_reason(
                a,
                same_pdb,
                residue_sets,
                size_tol=size_tol,
                contact_tol=contact_tol,
                charge_tol=charge_tol,
                jaccard_max=jaccard_max,
                min_neg_binding_score=min_neg_binding_score,
            )
            stats["drop_reasons"][reason] = int(stats["drop_reasons"].get(reason, 0)) + 1
            rec = {"anchor_sample_id": a_id, "pdb_id": str(a["pdb_id"]), "reason": reason}
            rec.update({k: int(v) for k, v in diag.items()})
            anchor_drop_records.append(rec)
            continue

        row_pairs = sorted(
            row_pairs,
            key=lambda d: (
                -d["negative_binding_score"],
                -d["negative_nonspecific_risk"],
                d["jaccard_residue_overlap"],
            ),
        )
        row_pairs = row_pairs[:max_neg_per_anchor]
        if row_pairs:
            stats["anchors_with_negatives"] += 1
            pairs.extend(row_pairs)
            stats["tier_usage"][used_tier] = int(stats["tier_usage"].get(used_tier, 0)) + 1
        else:
            stats["tier_usage"]["none"] = int(stats["tier_usage"].get("none", 0)) + 1

    stats["pairs_total"] = int(len(pairs))
    stats["mean_negatives_per_anchor"] = (
        float(len(pairs)) / float(stats["anchors_with_negatives"]) if stats["anchors_with_negatives"] else 0.0
    )
    stats["coverage"] = (
        float(stats["anchors_with_negatives"]) / float(stats["anchors_total"]) if stats["anchors_total"] else 0.0
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = output_dir / "hard_negative_pairs.parquet"
    out_csv = output_dir / "hard_negative_pairs.csv"
    out_json = output_dir / "hard_negative_report.json"

    df_out = pd.DataFrame(pairs)
    if not df_out.empty:
        pre_dedupe_anchor_ids = set(df_out["anchor_sample_id"].astype(str).tolist())
        # Pair key contract for v2: same key across positive and negative sites.
        # Use anchor sample's DNA sequence as the conditioning key for both arms.
        df_out["pair_key_sample_id"] = df_out["anchor_sample_id"].astype(str)
        df_out["pair_key_sequence"] = df_out["pair_key_sample_id"].map(seq_map).fillna("")

        # Diagnose reciprocal contradictions for scalar site-score training.
        edge = set(
            zip(
                df_out["anchor_sample_id"].astype(str).tolist(),
                df_out["negative_sample_id"].astype(str).tolist(),
            )
        )
        reciprocal_edges = sum(1 for a, b in edge if (b, a) in edge)
        stats["reciprocal_edge_ratio_before"] = float(reciprocal_edges / max(1, len(edge)))
        stats["bidirectional_pair_count_before"] = int(reciprocal_edges // 2)
        stats["pairs_total_before_dedupe"] = int(len(df_out))

        if dedupe_unordered_pairs:
            a = df_out["anchor_sample_id"].astype(str)
            b = df_out["negative_sample_id"].astype(str)
            lo = a.where(a < b, b)
            hi = b.where(a < b, a)
            df_out["_unordered_pair"] = lo + "||" + hi
            orient_score = (
                pd.to_numeric(df_out["anchor_num_contacts"], errors="coerce").fillna(0.0)
                - pd.to_numeric(df_out["negative_num_contacts"], errors="coerce").fillna(0.0)
            )
            df_out["_orient_score"] = orient_score.astype(float)
            key_cols: List[str] = []
            if str(dedupe_scope) == "key_conditioned":
                key_cols = ["pair_key_sample_id"]
            if str(dedupe_strategy) == "anchor_coverage":
                df_out = _dedupe_pairs_anchor_coverage(df_out, key_cols=key_cols)
            else:
                # Keep one directed edge for each unordered pair:
                # prefer orientation where anchor has stronger contact evidence.
                df_out = (
                    df_out.sort_values(
                        by=(["_unordered_pair"] + key_cols + ["_orient_score", "negative_binding_score"]),
                        ascending=([True] * (1 + len(key_cols)) + [False, False]),
                    )
                    .drop_duplicates(subset=(["_unordered_pair"] + key_cols), keep="first")
                    .drop(columns=["_unordered_pair", "_orient_score"])
                    .reset_index(drop=True)
                )

            edge2 = set(
                zip(
                    df_out["anchor_sample_id"].astype(str).tolist(),
                    df_out["negative_sample_id"].astype(str).tolist(),
                )
            )
            reciprocal_edges_after = sum(1 for x, y in edge2 if (y, x) in edge2)
            stats["reciprocal_edge_ratio_after"] = float(reciprocal_edges_after / max(1, len(edge2)))
            stats["bidirectional_pair_count_after"] = int(reciprocal_edges_after // 2)
            stats["pairs_total_after_dedupe"] = int(len(df_out))
            stats["anchors_with_negatives_after_dedupe"] = int(df_out["anchor_sample_id"].astype(str).nunique())
            post_dedupe_anchor_ids = set(df_out["anchor_sample_id"].astype(str).tolist())
            lost_anchor_ids = sorted(pre_dedupe_anchor_ids - post_dedupe_anchor_ids)
            stats["anchors_lost_by_dedupe"] = int(len(lost_anchor_ids))
            if lost_anchor_ids:
                for sid in lost_anchor_ids:
                    stats["drop_reasons"]["dedupe_unordered_pair_removed"] = int(
                        stats["drop_reasons"].get("dedupe_unordered_pair_removed", 0)
                    ) + 1
                    anchor_drop_records.append(
                        {
                            "anchor_sample_id": sid,
                            "pdb_id": "",
                            "reason": "dedupe_unordered_pair_removed",
                            "candidate_total": 0,
                            "jaccard_gt_max": 0,
                            "size_tol_fail": 0,
                            "contact_tol_fail": 0,
                            "charge_tol_fail": 0,
                            "tier2_risk_floor_fail": 0,
                            "neg_score_fail": 0,
                            "tier3_jaccard_gt_0.7": 0,
                            "tier3_no_best": 0,
                            "tier3_score_fail": 0,
                            "pass_tier1_like": 0,
                            "pass_tier2_like": 0,
                        }
                    )
    if not df_out.empty:
        df_out.to_parquet(out_parquet, index=False)
        df_out.to_csv(out_csv, index=False)
        stats["pairs_total"] = int(len(df_out))
        anchors_final = int(df_out["anchor_sample_id"].astype(str).nunique())
        stats["anchors_with_negatives"] = anchors_final
        stats["mean_negatives_per_anchor"] = float(len(df_out)) / float(max(1, anchors_final))
        stats["coverage"] = float(anchors_final) / float(max(1, stats["anchors_total"]))
    else:
        pd.DataFrame(columns=[
            "anchor_sample_id",
            "negative_sample_id",
            "pair_key_sample_id",
            "pair_key_sequence",
            "pdb_id",
            "protein_chain",
            "anchor_dna_chain",
            "negative_dna_chain",
            "anchor_site_id",
            "negative_site_id",
            "anchor_patch_id",
            "negative_patch_id",
            "anchor_patch_risk",
            "negative_patch_risk",
            "jaccard_residue_overlap",
            "anchor_interface_residue_count",
            "negative_interface_residue_count",
            "anchor_num_contacts",
            "negative_num_contacts",
            "anchor_pos_fraction",
            "negative_pos_fraction",
            "anchor_nonspecific_risk",
            "negative_nonspecific_risk",
            "negative_binding_score",
            "score_pos_sink",
            "score_aromatic",
            "score_hydrophobic_proxy",
            "score_pos_flat",
            "score_na_motif",
            "score_idr_flex",
            "score_offtarget_meta",
            "score_size_match",
            "score_contact_match",
            "score_overlap_soft",
            "hard_negative_type",
        ]).to_parquet(out_parquet, index=False)
        stats["pairs_total"] = 0
        stats["anchors_with_negatives"] = 0
        stats["mean_negatives_per_anchor"] = 0.0
        stats["coverage"] = 0.0
        stats["anchors_lost_by_dedupe"] = 0
    drop_json = output_dir / "hard_negative_drop_reasons.json"
    drop_csv = output_dir / "hard_negative_drop_reasons.csv"
    drop_json.write_text(
        json.dumps(
            {
                "drop_reasons": stats.get("drop_reasons", {}),
                "drop_count_total": int(sum(int(v) for v in stats.get("drop_reasons", {}).values())),
                "anchors_total": int(stats["anchors_total"]),
                "anchors_with_negatives": int(stats["anchors_with_negatives"]),
                "anchors_without_negatives": int(stats["anchors_total"] - stats["anchors_with_negatives"]),
                "anchors_lost_by_dedupe": int(stats.get("anchors_lost_by_dedupe", 0)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if anchor_drop_records:
        pd.DataFrame(anchor_drop_records).to_csv(drop_csv, index=False, encoding="utf-8")
    else:
        pd.DataFrame(columns=["anchor_sample_id", "pdb_id", "reason"]).to_csv(drop_csv, index=False, encoding="utf-8")
    out_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build biologically-plausible hard negatives for pretrain_v2.")
    parser.add_argument("--input_dir", required=True, help="Dataset root containing metadata.parquet and contacts.parquet.")
    parser.add_argument("--output_dir", required=True, help="Output directory for hard-negative pairs.")
    parser.add_argument(
        "--negative_strategy",
        choices=["dna_key", "legacy"],
        default="dna_key",
        help="dna_key: use other-DNA sites + adsorption fallback; legacy: size/charge tolerance tiers.",
    )
    parser.add_argument("--raw_cif_dir", default="", help="Raw CIF directory for adsorption fallback generation.")
    parser.add_argument("--python_exe", default=sys.executable)
    parser.add_argument("--hotspot_topk", type=int, default=4)
    parser.add_argument("--hotspot_seed_radius", type=float, default=10.0)
    parser.add_argument("--min_neg_per_anchor", type=int, default=10, help="Minimum negatives per anchor before adsorption fallback.")
    parser.add_argument("--use_adsorption_fallback", action="store_true", help="Enable adsorption-surface fallback in dna_key mode.")
    parser.set_defaults(use_adsorption_fallback=False)
    parser.add_argument("--max_jaccard_overlap", type=float, default=0.3, help="Max residue overlap allowed for negatives.")
    parser.add_argument("--adsorption_interface_tol", type=float, default=0.40, help="Relative tolerance on interface_residue_count when matching adsorption negatives.")
    parser.add_argument("--adsorption_contact_tol", type=float, default=0.50, help="Relative tolerance on num_contacts when matching adsorption negatives.")
    parser.add_argument("--adsorption_patch_tol", type=float, default=0.35, help="Relative tolerance on patch_node_count when matching adsorption negatives.")
    parser.add_argument("--adsorption_flat_tol", type=float, default=0.25, help="Absolute tolerance on site_flatness_pca when matching adsorption negatives.")
    parser.add_argument("--adsorption_pos_patch_tol", type=float, default=0.20, help="Absolute tolerance on positive_patch_score when matching adsorption negatives.")
    parser.add_argument("--adsorption_hydro_tol", type=float, default=0.20, help="Absolute tolerance on hydrophobic_patch_score when matching adsorption negatives.")
    parser.add_argument("--max_anchors", type=int, default=50, help="Maximum number of anchors to process (0 means all).")
    parser.add_argument("--size_tol", type=float, default=0.2, help="Relative tolerance for interface residue count matching.")
    parser.add_argument("--contact_tol", type=float, default=0.3, help="Relative tolerance for num_contacts matching.")
    parser.add_argument("--charge_tol", type=float, default=0.2, help="Absolute tolerance for pos_residue_fraction matching.")
    parser.add_argument("--jaccard_max", type=float, default=0.45, help="Max residue-set overlap; allow partial overlap but avoid near-duplicate sites.")
    parser.add_argument("--max_neg_per_anchor", type=int, default=10, help="Max negatives to keep for each anchor.")
    parser.add_argument("--disable_tier3_decoy", action="store_true", help="Disable best-effort decoy tier for lower label noise.")
    parser.add_argument("--min_neg_binding_score", type=float, default=0.0, help="Drop negative pairs with score below this threshold.")
    parser.add_argument(
        "--patch_overlap_jaccard",
        type=float,
        default=0.35,
        help="Jaccard threshold to merge nearby sites into the same patch (exosite-like group).",
    )
    parser.add_argument(
        "--hotspot_quantile",
        type=float,
        default=0.6,
        help="Within each protein, hotspot patches are those above this patch-risk quantile.",
    )
    parser.add_argument(
        "--hotspot_min_risk",
        type=float,
        default=0.30,
        help="Absolute minimum patch risk to be considered hotspot.",
    )
    parser.add_argument(
        "--dedupe_strategy",
        choices=["anchor_coverage", "contact_priority"],
        default="anchor_coverage",
        help="Orientation policy when deduping unordered pairs.",
    )
    parser.add_argument(
        "--dedupe_scope",
        choices=["key_conditioned", "global"],
        default="key_conditioned",
        help="Deduplicate unordered pair globally or per key sequence.",
    )
    parser.add_argument(
        "--disable_unordered_pair_dedupe",
        action="store_true",
        help="Allow reciprocal contradictory pairs (not recommended for scalar ranking heads).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable detailed progress logs.")
    parser.add_argument("--quiet", dest="verbose", action="store_false", help="Disable detailed progress logs.")
    parser.set_defaults(verbose=True)
    args = parser.parse_args()

    if args.negative_strategy == "dna_key":
        stats = build_negatives_by_dna_key(
            input_dir=Path(args.input_dir),
            output_dir=Path(args.output_dir),
            max_neg_per_anchor=args.max_neg_per_anchor,
            min_neg_per_anchor=args.min_neg_per_anchor,
            use_adsorption_fallback=bool(args.use_adsorption_fallback),
            raw_cif_dir=Path(args.raw_cif_dir) if args.raw_cif_dir else None,
            python_exe=str(args.python_exe),
            hotspot_topk=int(args.hotspot_topk),
            hotspot_seed_radius=float(args.hotspot_seed_radius),
            verbose=bool(args.verbose),
            max_jaccard_overlap=float(args.max_jaccard_overlap),
            adsorption_interface_tol=float(args.adsorption_interface_tol),
            adsorption_contact_tol=float(args.adsorption_contact_tol),
            adsorption_patch_tol=float(args.adsorption_patch_tol),
            adsorption_flat_tol=float(args.adsorption_flat_tol),
            adsorption_pos_patch_tol=float(args.adsorption_pos_patch_tol),
            adsorption_hydro_tol=float(args.adsorption_hydro_tol),
        )
    else:
        stats = build_hard_negatives(
            input_dir=Path(args.input_dir),
            output_dir=Path(args.output_dir),
            max_anchors=args.max_anchors,
            size_tol=args.size_tol,
            contact_tol=args.contact_tol,
            charge_tol=args.charge_tol,
            jaccard_max=args.jaccard_max,
            max_neg_per_anchor=args.max_neg_per_anchor,
            use_tier3_decoy=(not args.disable_tier3_decoy),
            min_neg_binding_score=args.min_neg_binding_score,
            dedupe_unordered_pairs=(not args.disable_unordered_pair_dedupe),
            dedupe_strategy=args.dedupe_strategy,
            dedupe_scope=args.dedupe_scope,
            patch_overlap_jaccard=args.patch_overlap_jaccard,
            hotspot_quantile=args.hotspot_quantile,
            hotspot_min_risk=args.hotspot_min_risk,
        )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
