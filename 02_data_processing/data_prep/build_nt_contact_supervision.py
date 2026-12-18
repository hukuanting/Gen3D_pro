#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _score_rows(df_nt: pd.DataFrame) -> pd.DataFrame:
    df = df_nt.copy()
    contact_count = df["contact_count"].to_numpy(dtype=np.float32)
    if contact_count.size:
        cc = np.log1p(contact_count)
        cc = cc / max(1e-6, float(np.quantile(cc, 0.95)))
    else:
        cc = np.zeros_like(contact_count)
    hb = np.clip(df["hbond_like_mean"].to_numpy(dtype=np.float32), 0.0, 1.0)
    base = np.clip(df["base_contact_frac"].to_numpy(dtype=np.float32), 0.0, 1.0)
    dist = np.clip(df["distance_closeness"].to_numpy(dtype=np.float32), 0.0, 1.0)
    score = 0.35 * cc + 0.30 * hb + 0.20 * base + 0.15 * dist
    df["nt_contact_score"] = np.clip(score, 0.0, 1.0)
    return df


def build_nt_supervision(metadata_path: Path, contacts_path: Path, output_path: Path) -> None:
    meta = pd.read_parquet(metadata_path)
    contacts = pd.read_parquet(contacts_path)
    required = {"sample_id", "dna_nt_index", "dna_atom_type", "distance_angstrom", "hbond_like"}
    missing = sorted(required - set(contacts.columns))
    if missing:
        raise RuntimeError(f"contacts.parquet missing columns: {missing}")
    meta_req = {"sample_id", "dna_sequence"}
    missing_meta = sorted(meta_req - set(meta.columns))
    if missing_meta:
        raise RuntimeError(f"metadata.parquet missing columns: {missing_meta}")

    meta = meta.copy()
    meta["sample_id"] = meta["sample_id"].astype(str)
    meta["dna_sequence"] = meta["dna_sequence"].fillna("").astype(str)
    meta["dna_length"] = meta["dna_sequence"].str.len().astype(int)

    c = contacts.copy()
    c["sample_id"] = c["sample_id"].astype(str)
    c["dna_nt_index"] = pd.to_numeric(c["dna_nt_index"], errors="coerce").fillna(-1).astype(int)
    c = c[c["dna_nt_index"] >= 0].copy()
    c["is_base"] = (c["dna_atom_type"].astype(str) == "base").astype(np.float32)
    c["is_backbone"] = (c["dna_atom_type"].astype(str) == "backbone").astype(np.float32)
    c["hbond_like"] = pd.to_numeric(c["hbond_like"], errors="coerce").fillna(0.0).astype(np.float32)
    c["distance_angstrom"] = pd.to_numeric(c["distance_angstrom"], errors="coerce").fillna(99.0).astype(np.float32)
    c["distance_closeness"] = np.clip((6.0 - c["distance_angstrom"].to_numpy(dtype=np.float32)) / 3.5, 0.0, 1.0)

    grouped = (
        c.groupby(["sample_id", "dna_nt_index"], sort=False)
        .agg(
            contact_count=("dna_nt_index", "size"),
            hbond_like_mean=("hbond_like", "mean"),
            base_contact_frac=("is_base", "mean"),
            backbone_contact_frac=("is_backbone", "mean"),
            min_distance=("distance_angstrom", "min"),
            distance_closeness=("distance_closeness", "max"),
        )
        .reset_index()
    )
    grouped = _score_rows(grouped)

    rows = []
    by_sid = {sid: g for sid, g in grouped.groupby("sample_id", sort=False)}
    for _, r in meta[["sample_id", "dna_sequence", "dna_length"]].iterrows():
        sid = str(r["sample_id"])
        seq = str(r["dna_sequence"])
        L = int(r["dna_length"])
        score = np.zeros((L,), dtype=np.float32)
        mask = np.zeros((L,), dtype=np.float32)
        base = np.zeros((L,), dtype=np.float32)
        backbone = np.zeros((L,), dtype=np.float32)
        hbond = np.zeros((L,), dtype=np.float32)
        if sid in by_sid:
            g = by_sid[sid]
            for _, rr in g.iterrows():
                idx = int(rr["dna_nt_index"])
                if 0 <= idx < L:
                    score[idx] = float(rr["nt_contact_score"])
                    mask[idx] = 1.0
                    base[idx] = float(rr["base_contact_frac"])
                    backbone[idx] = float(rr["backbone_contact_frac"])
                    hbond[idx] = float(rr["hbond_like_mean"])
        rows.append(
            {
                "sample_id": sid,
                "dna_sequence": seq,
                "dna_length": L,
                "nt_contact_mask": mask,
                "nt_contact_score": score,
                "nt_base_contact_frac": base,
                "nt_backbone_contact_frac": backbone,
                "nt_hbond_score": hbond,
            }
        )

    out_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(output_path, index=False)
    print(
        {
            "output": str(output_path),
            "rows": len(out_df),
            "nonzero_samples": int(sum(np.asarray(x).sum() > 0 for x in out_df["nt_contact_mask"])),
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build nucleotide-level contact supervision cache from contacts.parquet.")
    ap.add_argument("--metadata_path", required=True)
    ap.add_argument("--contacts_path", required=True)
    ap.add_argument("--output_path", required=True)
    args = ap.parse_args()
    build_nt_supervision(Path(args.metadata_path), Path(args.contacts_path), Path(args.output_path))


if __name__ == "__main__":
    main()
