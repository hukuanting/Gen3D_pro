from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


DNA3_TO_1 = {
    "DA": "A",
    "DC": "C",
    "DG": "G",
    "DT": "T",
    "DI": "G",
    "A": "A",
    "C": "C",
    "G": "G",
    "T": "T",
}

EXCLUDED_RCSB_COMPLEX_IDS = {"7F49", "4WB2"}


def _safe_float(v, default=np.nan) -> float:
    try:
        if pd.isna(v):
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _build_target_name_map(unified_csv: Path, lit_csv: Path) -> dict[str, str]:
    names: dict[str, list[str]] = {}
    for path in [unified_csv, lit_csv]:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        uni_col = "uniprot_id" if "uniprot_id" in df.columns else None
        tgt_col = "target_name" if "target_name" in df.columns else None
        if uni_col is None or tgt_col is None:
            continue
        for _, row in df.iterrows():
            uni = str(row.get(uni_col, "") or "").strip().upper()
            tgt = str(row.get(tgt_col, "") or "").strip()
            if not uni or uni == "NAN" or not tgt or tgt.lower() == "nan":
                continue
            names.setdefault(uni, []).append(tgt)
    out: dict[str, str] = {}
    for uni, vals in names.items():
        vc = pd.Series(vals).value_counts()
        out[uni] = str(vc.index[0])
    return out


def _load_existing_output_rows(output_csv: Path) -> pd.DataFrame:
    output_parquet = output_csv.with_suffix(".parquet")
    if output_parquet.exists():
        return pd.read_parquet(output_parquet).copy()
    if output_csv.exists():
        return pd.read_csv(output_csv).copy()
    return pd.DataFrame()


def _rebuild_literature_rows_from_dataset_pass(
    dataset_dir: Path,
    unified_csv: Path,
) -> list[dict]:
    if not dataset_dir.exists() or not unified_csv.exists():
        return []
    unified_df = pd.read_csv(unified_csv).copy()
    pat = re.compile(r"^([a-z0-9]+)_(\d+)_dna_complex$", re.I)
    rows: list[dict] = []
    for cif_path in sorted(dataset_dir.glob("*_dna_complex.cif")):
        m = pat.match(cif_path.stem)
        if not m:
            continue
        uni_token = str(m.group(1)).upper()
        row_idx = int(m.group(2))
        if row_idx < 0 or row_idx >= len(unified_df):
            continue
        src = unified_df.iloc[row_idx]
        uniprot_raw = str(src.get("uniprot_id", "") or "").strip().upper()
        uniprot_tokens = [tok.strip() for tok in uniprot_raw.split(",") if tok.strip()]
        uniprot_id = uniprot_tokens[0] if uniprot_tokens else uniprot_raw
        if uniprot_tokens and uni_token and uni_token not in uniprot_tokens:
            continue
        if not uniprot_tokens and uniprot_id and uni_token and uniprot_id != uni_token:
            continue
        sequence = str(src.get("sequence", "") or "").strip().upper()
        if not sequence:
            continue
        structure_file = str(src.get("structure_file", "") or "").strip()
        structure_stem = Path(structure_file).stem.upper() if structure_file else ""
        pure_path = Path("01_raw_data/finetune/protein_structures") / structure_file if structure_file else Path("")
        conf_path = cif_path.with_name(f"{cif_path.stem}_confidences.json")
        conf = {}
        if conf_path.exists():
            try:
                conf = json.loads(conf_path.read_text(encoding="utf-8"))
            except Exception:
                conf = {}
        iptm = _safe_float(conf.get("iptm", np.nan), np.nan)
        ptm = _safe_float(conf.get("ptm", np.nan), np.nan)
        ranking = _safe_float(conf.get("ranking_score", np.nan), np.nan)
        struct_conf = 0.0 if np.isnan(ranking) else float(np.nanmean([iptm, ptm, ranking]))
        rows.append(
            {
                "record_id": f"LIT::{uni_token}_{row_idx}_DNA_COMPLEX",
                "branch": "literature_af3",
                "supervision_strength": "weak_structure",
                "contrastive_source": "literature_af3",
                "split_group": uniprot_id,
                "uniprot_id": uniprot_id,
                "target_name": str(src.get("target_name", "") or "").strip(),
                "complex_id": f"{uni_token}_{row_idx}_DNA_COMPLEX",
                "complex_structure_path": str(cif_path.resolve()),
                "pure_protein_id": structure_stem,
                "pure_protein_path": str(pure_path.resolve()) if pure_path.exists() else "",
                "pure_protein_source": "protein_structures" if pure_path.exists() else "",
                "aptamer_sequence": sequence,
                "aptamer_sequence_raw": sequence,
                "aptamer_sequence_model": sequence,
                "has_clean_dna_sequence_supervision": 1,
                "enable_sequence_loss": 1,
                "dna_length": int(len(sequence)),
                "kd_nm": _safe_float(src.get("kd_nm", np.nan), np.nan),
                "has_kd_supervision": int(np.isfinite(_safe_float(src.get("kd_nm", np.nan), np.nan))),
                "has_site_supervision": 1,
                "has_strong_structure_supervision": 0,
                "has_contrastive_supervision": 0,
                "structure_confidence": struct_conf,
                "structure_loss_weight": float(np.clip(struct_conf, 0.05, 1.0)),
                "conf_available": int(conf_path.exists()),
                "completeness_label": "",
                "declared_cov_source": _safe_float(src.get("coverage_pct", np.nan), np.nan),
                "observed_cov_source": _safe_float(src.get("coverage_pct", np.nan), np.nan),
                "source_table": str(unified_csv.name),
                "af3_confidence_path": str(conf_path.resolve()) if conf_path.exists() else "",
                "mapping_status": "ready",
                "dna_chain_id": "",
            }
        )
    return rows


def _extract_longest_dna_sequence_info(cif_path: Path) -> tuple[str, str, int]:
    d = MMCIF2Dict(str(cif_path))
    ids = d.get("_entity_poly.entity_id", [])
    types = d.get("_entity_poly.type", [])
    seqs = d.get("_entity_poly.pdbx_seq_one_letter_code_can", [])
    best_raw = ""
    best_model = ""
    best_clean = 0
    if ids and types and seqs:
        for entity_id, poly_type, seq in zip(ids, types, seqs):
            pt = str(poly_type).lower()
            if "deoxyribonucleotide" not in pt and "ribonucleotide" not in pt:
                continue
            s = "".join(str(seq).split()).upper()
            s = s.replace("(", "").replace(")", "")
            if not s:
                continue
            s_model = "".join(ch if ch in {"A", "C", "G", "T"} else "X" for ch in s)
            s_clean = int("X" not in s_model and "U" not in s)
            if len(s_model) > len(best_model):
                best_raw = s
                best_model = s_model
                best_clean = s_clean
    if best_model:
        return best_raw, best_model, best_clean

    ep_ids = d.get("_entity_poly_seq.entity_id", [])
    ep_mons = d.get("_entity_poly_seq.mon_id", [])
    poly_type_by_id = {}
    for entity_id, poly_type in zip(ids, types):
        poly_type_by_id[str(entity_id)] = str(poly_type).lower()
    seq_by_entity: dict[str, list[str]] = {}
    for entity_id, mon in zip(ep_ids, ep_mons):
        if "deoxyribonucleotide" not in poly_type_by_id.get(str(entity_id), "") and "ribonucleotide" not in poly_type_by_id.get(str(entity_id), ""):
            continue
        mon_u = str(mon).strip().upper()
        base = DNA3_TO_1.get(mon_u, "")
        seq_by_entity.setdefault(str(entity_id), []).append(base if base else "X")
    if seq_by_entity:
        candidates: list[tuple[str, str, int]] = []
        for toks in seq_by_entity.values():
            raw = "".join(toks)
            model = raw
            clean = int("X" not in model)
            if model:
                candidates.append((raw, model, clean))
        if candidates:
            candidates.sort(key=lambda x: len(x[1]), reverse=True)
            return candidates[0]
    return "", "", 0


def _extract_dna_chain_sequence_rows(cif_path: Path) -> list[dict[str, str | int]]:
    d = MMCIF2Dict(str(cif_path))
    ids = d.get("_entity_poly.entity_id", [])
    types = d.get("_entity_poly.type", [])
    seqs = d.get("_entity_poly.pdbx_seq_one_letter_code_can", [])
    strands = d.get("_entity_poly.pdbx_strand_id", [])
    rows: list[dict[str, str | int]] = []

    def _normalize_seq(seq: str) -> tuple[str, str, int]:
        s = "".join(str(seq).split()).upper()
        s = s.replace("(", "").replace(")", "")
        s_model = "".join(ch if ch in {"A", "C", "G", "T"} else "X" for ch in s)
        s_clean = int("X" not in s_model and "U" not in s)
        return s, s_model, s_clean

    if ids and types and seqs and strands:
        for entity_id, poly_type, seq, strand_field in zip(ids, types, seqs, strands):
            pt = str(poly_type).lower()
            if "deoxyribonucleotide" not in pt and "ribonucleotide" not in pt:
                continue
            raw, model, clean = _normalize_seq(str(seq))
            if not model:
                continue
            chain_ids = [c.strip() for c in str(strand_field).replace(" ", "").split(",") if c.strip()]
            for chain_id in chain_ids:
                rows.append(
                    {
                        "entity_id": str(entity_id),
                        "dna_chain_id": str(chain_id),
                        "aptamer_sequence_raw": raw,
                        "aptamer_sequence_model": model,
                        "has_clean_dna_sequence_supervision": int(clean),
                        "dna_length": int(len(model)),
                    }
                )
    if rows:
        return rows

    ep_ids = d.get("_entity_poly_seq.entity_id", [])
    ep_mons = d.get("_entity_poly_seq.mon_id", [])
    poly_type_by_id = {str(entity_id): str(poly_type).lower() for entity_id, poly_type in zip(ids, types)}
    strand_by_id = {str(entity_id): str(strand_field) for entity_id, strand_field in zip(ids, strands)}
    seq_by_entity: dict[str, list[str]] = {}
    for entity_id, mon in zip(ep_ids, ep_mons):
        if "deoxyribonucleotide" not in poly_type_by_id.get(str(entity_id), "") and "ribonucleotide" not in poly_type_by_id.get(str(entity_id), ""):
            continue
        mon_u = str(mon).strip().upper()
        base = DNA3_TO_1.get(mon_u, "")
        seq_by_entity.setdefault(str(entity_id), []).append(base if base else "X")
    for entity_id, toks in seq_by_entity.items():
        raw = "".join(toks)
        model = raw
        clean = int("X" not in model)
        chain_ids = [c.strip() for c in str(strand_by_id.get(entity_id, "")).replace(" ", "").split(",") if c.strip()]
        for chain_id in chain_ids:
            rows.append(
                {
                    "entity_id": str(entity_id),
                    "dna_chain_id": str(chain_id),
                    "aptamer_sequence_raw": raw,
                    "aptamer_sequence_model": model,
                    "has_clean_dna_sequence_supervision": int(clean),
                    "dna_length": int(len(model)),
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a unified finetune master metadata table from literature(AF3) and RCSB+apo sources.")
    ap.add_argument("--literature_csv", default="01_raw_data/finetune/finetune_literature_canonical.csv")
    ap.add_argument("--rcsb_mapping_csv", default="experiments/sandbox/rcsb_apo_mapping.csv")
    ap.add_argument("--rcsb_completeness_csv", default="experiments/sandbox/rcsb_apo_completeness_v2.csv")
    ap.add_argument("--rcsb_complex_dir", default="experiments/sandbox/rcsb_complexes")
    ap.add_argument("--rcsb_apo_dir", default="experiments/sandbox/rcsb_apo_structures")
    ap.add_argument("--unified_csv", default="01_raw_data/finetune/unified_aptamers_with_uniprot_verified_updated_v6.csv")
    ap.add_argument("--output_csv", default="01_raw_data/finetune/finetune_master_metadata.csv")
    args = ap.parse_args()

    lit_csv = Path(args.literature_csv)
    map_csv = Path(args.rcsb_mapping_csv)
    comp_csv = Path(args.rcsb_completeness_csv)
    complex_dir = Path(args.rcsb_complex_dir)
    apo_dir = Path(args.rcsb_apo_dir)
    unified_csv = Path(args.unified_csv)
    output_csv = Path(args.output_csv)
    output_parquet = output_csv.with_suffix(".parquet")
    report_json = output_csv.with_suffix(".report.json")

    target_name_map = _build_target_name_map(unified_csv, lit_csv)

    lit_rows: list[dict] = []
    if lit_csv.exists():
        lit_df = pd.read_csv(lit_csv).copy()
        for _, r in lit_df.iterrows():
            uni = str(r.get("uniprot_id", "") or "").strip().upper()
            rec = str(r.get("recommended_pdb", "") or "").strip().upper()
            lit_rows.append(
                {
                    "record_id": f"LIT::{str(r['mapping_key'])}",
                    "branch": "literature_af3",
                    "supervision_strength": "weak_structure",
                    "contrastive_source": "literature_af3",
                    "split_group": uni,
                    "uniprot_id": uni,
                    "target_name": str(r.get("target_name", "") or "").strip(),
                    "complex_id": str(r["mapping_key"]),
                    "complex_structure_path": str(r["af3_complex_path"]),
                    "pure_protein_id": rec if rec and rec != "NAN" else Path(str(r["pure_protein_path"])).stem.upper(),
                    "pure_protein_path": str(r["pure_protein_path"]),
                    "pure_protein_source": str(r.get("pure_protein_source", "")),
                    "aptamer_sequence": str(r["sequence_clean"]),
                    "aptamer_sequence_raw": str(r["sequence_clean"]),
                    "aptamer_sequence_model": str(r["sequence_clean"]),
                    "has_clean_dna_sequence_supervision": 1,
                    "enable_sequence_loss": 1,
                    "dna_length": int(r["dna_length"]),
                    "kd_nm": _safe_float(r.get("kd_nm", np.nan), np.nan),
                    "has_kd_supervision": int(r.get("has_kd", 0)),
                    "has_site_supervision": 1,
                    "has_strong_structure_supervision": 0,
                    "has_contrastive_supervision": 0,
                    "structure_confidence": float(0.0 if pd.isna(r.get("ranking_score")) else np.nanmean([_safe_float(r.get("iptm")), _safe_float(r.get("ptm")), _safe_float(r.get("ranking_score"))])),
                    "structure_loss_weight": float(np.clip(0.0 if pd.isna(r.get("ranking_score")) else np.nanmean([_safe_float(r.get("iptm")), _safe_float(r.get("ptm")), _safe_float(r.get("ranking_score"))]), 0.05, 1.0)),
                    "conf_available": int(r.get("conf_available", 0)),
                    "completeness_label": "",
                    "declared_cov_source": np.nan,
                    "observed_cov_source": np.nan,
                    "source_table": str(unified_csv.name),
                    "af3_confidence_path": str(r.get("af3_confidence_path", "")),
                    "mapping_status": "ready",
                    "dna_chain_id": "",
                }
            )
    else:
        rebuilt_rows = _rebuild_literature_rows_from_dataset_pass(
            dataset_dir=Path("01_raw_data/finetune/finetune_dataset_pass"),
            unified_csv=unified_csv,
        )
        if rebuilt_rows:
            lit_rows = rebuilt_rows
            print(f"[INFO] literature_csv not found: {lit_csv}. Rebuilt {len(lit_rows)} literature_af3 rows from finetune_dataset_pass.", flush=True)
        else:
            existing_df = _load_existing_output_rows(output_csv)
            if not existing_df.empty and "branch" in existing_df.columns:
                lit_keep = existing_df[existing_df["branch"].astype(str) == "literature_af3"].copy()
                if not lit_keep.empty:
                    lit_rows = lit_keep.to_dict("records")
                    print(f"[INFO] literature_csv not found: {lit_csv}. Reusing {len(lit_rows)} existing literature_af3 rows.", flush=True)
                else:
                    print(f"[INFO] literature_csv not found: {lit_csv}. No existing literature_af3 rows to reuse.", flush=True)
            if not lit_rows:
                print(f"[WARN] literature_csv not found: {lit_csv}. Failed to rebuild literature_af3 rows; building RCSB-only output.", flush=True)

    map_df = pd.read_csv(map_csv).copy()
    comp_df = pd.read_csv(comp_csv).copy()
    rcsb_df = map_df.merge(comp_df, on=["source_pdb", "source_entity_id", "source_uniprot_id", "candidate_pdb"], how="left")
    rcsb_rows: list[dict] = []
    for _, r in rcsb_df.iterrows():
        source_pdb = str(r["source_pdb"]).upper()
        if source_pdb in EXCLUDED_RCSB_COMPLEX_IDS:
            continue
        candidate_pdb = str(r["candidate_pdb"])
        complex_path = complex_dir / f"{source_pdb}.cif"
        apo_path = apo_dir / f"{candidate_pdb}.cif"
        dna_chain_rows = _extract_dna_chain_sequence_rows(complex_path) if complex_path.exists() else []
        if not dna_chain_rows:
            continue
        uni_raw = r.get("source_uniprot_id", "")
        uni = "" if pd.isna(uni_raw) else str(uni_raw).strip().upper()
        if uni == "NAN":
            uni = ""
        for dna_row in dna_chain_rows:
            dna_seq_raw = str(dna_row["aptamer_sequence_raw"])
            dna_seq_model = str(dna_row["aptamer_sequence_model"])
            dna_seq_clean = int(dna_row["has_clean_dna_sequence_supervision"])
            dna_chain_id = str(dna_row["dna_chain_id"])
            rcsb_rows.append(
                {
                    "record_id": f"RCSB::{source_pdb}::{dna_chain_id}",
                    "branch": "rcsb_real",
                    "supervision_strength": "strong_structure",
                    "contrastive_source": "rcsb_real",
                    "split_group": uni if uni else source_pdb,
                    "uniprot_id": uni,
                    "target_name": target_name_map.get(uni, source_pdb),
                    "complex_id": source_pdb,
                    "complex_structure_path": str(complex_path.resolve()) if complex_path.exists() else "",
                    "pure_protein_id": candidate_pdb,
                    "pure_protein_path": str(apo_path.resolve()) if apo_path.exists() else "",
                    "pure_protein_source": "rcsb_apo_structures",
                    "aptamer_sequence": dna_seq_model,
                    "aptamer_sequence_raw": dna_seq_raw,
                    "aptamer_sequence_model": dna_seq_model,
                    "has_clean_dna_sequence_supervision": int(dna_seq_clean),
                    "enable_sequence_loss": int(dna_seq_clean),
                    "dna_length": int(dna_row["dna_length"]),
                    "dna_chain_id": dna_chain_id,
                    "kd_nm": np.nan,
                    "has_kd_supervision": 0,
                    "has_site_supervision": 1,
                    "has_strong_structure_supervision": 1,
                    "has_contrastive_supervision": 1,
                    "structure_confidence": 1.0,
                    "structure_loss_weight": 1.0,
                    "conf_available": 1,
                    "completeness_label": str(r.get("completeness_label", "")),
                    "declared_cov_source": _safe_float(r.get("declared_cov_source", np.nan), np.nan),
                    "observed_cov_source": _safe_float(r.get("observed_cov_source", np.nan), np.nan),
                    "source_table": str(map_csv.name),
                    "af3_confidence_path": "",
                    "mapping_status": "ready" if str(r.get("completeness_label", "")).lower() in {"excellent", "good", "partial"} else "review",
                }
            )

    out_df = pd.DataFrame(lit_rows + rcsb_rows)
    out_df = out_df.sort_values(["branch", "uniprot_id", "complex_id"]).reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    out_df.to_parquet(output_parquet, index=False)

    report = {
        "total_rows": int(len(out_df)),
        "branch_counts": out_df["branch"].value_counts().to_dict(),
        "with_kd_count": int(out_df["has_kd_supervision"].sum()),
        "strong_structure_count": int(out_df["has_strong_structure_supervision"].sum()),
        "sequence_loss_enabled_count": int(out_df["enable_sequence_loss"].sum()),
        "ready_count": int((out_df["mapping_status"] == "ready").sum()),
        "unique_uniprot": int(out_df["uniprot_id"].replace("", np.nan).dropna().nunique()),
        "output_csv": str(output_csv),
        "output_parquet": str(output_parquet),
    }
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
