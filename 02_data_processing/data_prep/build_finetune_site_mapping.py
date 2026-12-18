from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from Bio.PDB import NeighborSearch
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from scripts.core.structure_loading import load_structure


AA3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
    "SEC": "C",
    "PYL": "K",
}

DNA_NAMES = {"DA", "DT", "DC", "DG", "DI", "A", "T", "C", "G"}

_ALIGNER = None


def _get_aligner() -> PairwiseAligner:
    global _ALIGNER
    if _ALIGNER is None:
        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 2.0
        aligner.mismatch_score = -1.0
        aligner.open_gap_score = -2.0
        aligner.extend_gap_score = -0.5
        if hasattr(aligner, "max_number_of_alignments"):
            aligner.max_number_of_alignments = 1
        _ALIGNER = aligner
    return _ALIGNER


def _is_aa_res(res) -> bool:
    hetflag = str(res.id[0]).strip()
    if hetflag and hetflag != " ":
        return False
    return res.get_resname().strip().upper() in AA3_TO_1


def _is_dna_res(res) -> bool:
    hetflag = str(res.id[0]).strip()
    if hetflag and hetflag != " ":
        return False
    rn = res.get_resname().strip().upper()
    return rn in DNA_NAMES


def _load_structure(path: Path):
    return load_structure(path)


def _as_list(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v]
    return [str(v)]


def _protein_chain_entity_map(cif_path: Path) -> dict[str, str]:
    if cif_path.suffix.lower() != ".cif":
        return {}
    d = MMCIF2Dict(str(cif_path))
    out: dict[str, str] = {}

    # Bio.PDB's MMCIFParser usually exposes auth_asym_id as chain.id, not label_asym_id.
    # Use atom_site auth<->entity mapping first so chain_filter matches parsed chain ids.
    auth_ids = _as_list(d.get("_atom_site.auth_asym_id", []))
    label_entity_ids = _as_list(d.get("_atom_site.label_entity_id", []))
    for auth_id, entity_id in zip(auth_ids, label_entity_ids):
        auth_id = str(auth_id).strip()
        entity_id = str(entity_id).strip()
        if auth_id and entity_id and auth_id not in out:
            out[auth_id] = entity_id

    # Fallback: entity_poly.pdbx_strand_id is also typically auth-style chain ids.
    poly_entity_ids = _as_list(d.get("_entity_poly.entity_id", []))
    poly_strands = _as_list(d.get("_entity_poly.pdbx_strand_id", []))
    for entity_id, strand_field in zip(poly_entity_ids, poly_strands):
        for chain_id in str(strand_field).replace(" ", "").split(","):
            if chain_id and chain_id not in out:
                out[chain_id] = str(entity_id).strip()

    # Final fallback: keep label_asym_id mapping in case a parser exposes label ids.
    asym_ids = _as_list(d.get("_struct_asym.id", []))
    entity_ids = _as_list(d.get("_struct_asym.entity_id", []))
    for asym_id, entity_id in zip(asym_ids, entity_ids):
        asym_id = str(asym_id).strip()
        entity_id = str(entity_id).strip()
        if asym_id and entity_id and asym_id not in out:
            out[asym_id] = entity_id
    return out


def _collect_chain_residues(model) -> dict[str, list]:
    out: dict[str, list] = {}
    for ch in model.get_chains():
        rr = [r for r in ch if _is_aa_res(r)]
        if rr:
            out[str(ch.id)] = rr
    return out


def _collect_dna_chains(model) -> list:
    out = []
    for ch in model.get_chains():
        rr = [r for r in ch if _is_dna_res(r)]
        if rr:
            out.append(ch)
    return out


def _residue_seq(reslist: list) -> str:
    return "".join(AA3_TO_1.get(r.get_resname().strip().upper(), "X") for r in reslist)


def _contact_residues(model, protein_chain_filter: set[str] | None, cutoff: float = 5.0) -> set[tuple[str, int]]:
    protein_atoms = []
    dna_res = []
    for ch in model.get_chains():
        cid = str(ch.id)
        if protein_chain_filter is None or cid in protein_chain_filter:
            for r in ch:
                if _is_aa_res(r):
                    protein_atoms.extend(list(r.get_atoms()))
        for r in ch:
            if _is_dna_res(r):
                dna_res.append(r)
    if not protein_atoms or not dna_res:
        return set()
    ns = NeighborSearch(protein_atoms)
    out: set[tuple[str, int]] = set()
    for dres in dna_res:
        for atom in dres.get_atoms():
            near = ns.search(atom.coord, cutoff, level="R")
            for pres in near:
                if not _is_aa_res(pres):
                    continue
                pchain = str(pres.get_parent().id)
                if protein_chain_filter is not None and pchain not in protein_chain_filter:
                    continue
                out.add((pchain, int(pres.id[1])))
    return out


def _map_chain_residues(src_res: list, tgt_res: list) -> tuple[dict[tuple[str, int], tuple[str, int]], dict[str, float]]:
    seq1 = _residue_seq(src_res)
    seq2 = _residue_seq(tgt_res)
    if not seq1 or not seq2:
        return {}, {"identity": 0.0, "cov_src": 0.0, "cov_tgt": 0.0}
    aln = _get_aligner().align(seq1, seq2)[0]
    mapping: dict[tuple[str, int], tuple[str, int]] = {}
    matches = 0
    span_src = 0
    span_tgt = 0
    for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
        span_src += a1 - a0
        span_tgt += b1 - b0
        for i, j in zip(range(a0, a1), range(b0, b1)):
            sr = src_res[i]
            tr = tgt_res[j]
            sk = (str(sr.get_parent().id), int(sr.id[1]))
            tk = (str(tr.get_parent().id), int(tr.id[1]))
            mapping[sk] = tk
            if AA3_TO_1.get(sr.get_resname().strip().upper(), "X") == AA3_TO_1.get(tr.get_resname().strip().upper(), "X"):
                matches += 1
    ident = float(matches / max(span_src, span_tgt, 1))
    return mapping, {
        "identity": ident,
        "cov_src": float(span_src / max(len(seq1), 1)),
        "cov_tgt": float(span_tgt / max(len(seq2), 1)),
    }


def _best_chain_match(src_chain_id: str, src_res: list, pure_chains: dict[str, list], used_targets: set[str]) -> tuple[str, dict, dict] | None:
    best = None
    for tgt_chain_id, tgt_res in pure_chains.items():
        if tgt_chain_id in used_targets:
            continue
        mapping, metrics = _map_chain_residues(src_res, tgt_res)
        score = (metrics["cov_src"], metrics["identity"], metrics["cov_tgt"], len(mapping))
        if best is None or score > best[0]:
            best = (score, tgt_chain_id, mapping, metrics)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _stringify_residue_keys(keys: set[tuple[str, int]]) -> str:
    return ";".join(f"{ch}:{resseq}" for ch, resseq in sorted(keys))


def main() -> None:
    ap = argparse.ArgumentParser(description="Build complex->pure-protein site mapping manifest for finetune.")
    ap.add_argument("--master_metadata", default="01_raw_data/finetune/finetune_master_metadata.parquet")
    ap.add_argument("--rcsb_mapping_csv", default="experiments/sandbox/rcsb_apo_mapping.csv")
    ap.add_argument("--output_csv", default="01_raw_data/finetune/finetune_site_mapping.csv")
    ap.add_argument("--contact_cutoff", type=float, default=5.0)
    args = ap.parse_args()

    master_path = Path(args.master_metadata)
    out_csv = Path(args.output_csv)
    if master_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(master_path).copy()
    else:
        df = pd.read_csv(master_path).copy()

    rcsb_map = pd.read_csv(args.rcsb_mapping_csv).copy() if Path(args.rcsb_mapping_csv).exists() else pd.DataFrame()
    rcsb_entity_map = {
        str(r["source_pdb"]).upper(): str(r["source_entity_id"])
        for _, r in rcsb_map.iterrows()
    } if not rcsb_map.empty else {}

    out_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    complex_only_fallback_count = 0

    for _, row in df.iterrows():
        record_id = str(row["record_id"])
        branch = str(row["branch"])
        complex_path_str = str(row.get("complex_structure_path", "") or "").strip()
        pure_path_str = str(row.get("pure_protein_path", "") or "").strip()
        complex_path = Path(complex_path_str) if complex_path_str else Path()
        pure_path = Path(pure_path_str) if pure_path_str else Path()
        if not complex_path_str or not complex_path.is_file():
            errors.append({"record_id": record_id, "stage": "path", "error": "missing_structure_path"})
            continue
        pure_fallback_used = 0
        if not pure_path_str or not pure_path.is_file():
            if branch == "literature_af3":
                pure_path = complex_path
                pure_fallback_used = 1
                complex_only_fallback_count += 1
            else:
                errors.append({"record_id": record_id, "stage": "path", "error": "missing_structure_path"})
                continue
        try:
            complex_model = next(_load_structure(complex_path).get_models())
            pure_model = next(_load_structure(pure_path).get_models())
        except Exception as e:  # noqa: BLE001
            errors.append({"record_id": record_id, "stage": "parse", "error": str(e)})
            continue

        complex_protein = _collect_chain_residues(complex_model)
        pure_protein = _collect_chain_residues(pure_model)
        if not complex_protein or not pure_protein:
            errors.append({"record_id": record_id, "stage": "chain", "error": "missing_protein_chain"})
            continue

        chain_filter = None
        source_entity_id = ""
        if branch == "rcsb_real":
            source_pdb = str(row["complex_id"]).upper()
            source_entity_id = rcsb_entity_map.get(source_pdb, "")
            if source_entity_id and complex_path.suffix.lower() == ".cif":
                entity_by_chain = _protein_chain_entity_map(complex_path)
                chain_filter = {cid for cid, eid in entity_by_chain.items() if eid == source_entity_id}
                if not chain_filter:
                    chain_filter = None

        contact_keys = _contact_residues(complex_model, chain_filter, cutoff=float(args.contact_cutoff))
        if not contact_keys:
            errors.append({"record_id": record_id, "stage": "contacts", "error": "no_contact_residues"})
            continue

        contact_by_chain: dict[str, set[tuple[str, int]]] = {}
        for ck in contact_keys:
            contact_by_chain.setdefault(ck[0], set()).add(ck)

        used_targets: set[str] = set()
        full_mapping: dict[tuple[str, int], tuple[str, int]] = {}
        chain_pairs: list[str] = []
        mapping_scores: list[dict[str, float]] = []

        for src_chain_id, src_contact_keys in sorted(contact_by_chain.items()):
            src_res = complex_protein.get(src_chain_id)
            if not src_res:
                continue
            best = _best_chain_match(src_chain_id, src_res, pure_protein, used_targets)
            if best is None:
                continue
            tgt_chain_id, chain_mapping, metrics = best
            used_targets.add(tgt_chain_id)
            full_mapping.update(chain_mapping)
            chain_pairs.append(f"{src_chain_id}->{tgt_chain_id}")
            mapping_scores.append(metrics)

        mapped_contact_keys = {full_mapping[k] for k in contact_keys if k in full_mapping}
        mapped_ratio = float(len(mapped_contact_keys) / max(len(contact_keys), 1))
        mean_identity = float(np.mean([m["identity"] for m in mapping_scores])) if mapping_scores else 0.0
        mean_cov_src = float(np.mean([m["cov_src"] for m in mapping_scores])) if mapping_scores else 0.0
        mean_cov_tgt = float(np.mean([m["cov_tgt"] for m in mapping_scores])) if mapping_scores else 0.0

        if mapped_ratio >= 0.95 and mean_identity >= 0.95:
            status = "excellent"
        elif mapped_ratio >= 0.75 and mean_identity >= 0.85:
            status = "good"
        elif mapped_ratio >= 0.50:
            status = "partial"
        else:
            status = "poor"

        out_rows.append(
            {
                "record_id": record_id,
                "branch": branch,
                "complex_id": str(row["complex_id"]),
                "uniprot_id": str(row.get("uniprot_id", "") or ""),
                "complex_structure_path": str(complex_path.resolve()),
                "pure_protein_path": str(pure_path.resolve()),
                "pure_protein_fallback_used": int(pure_fallback_used),
                "source_entity_id": source_entity_id,
                "complex_contact_residue_count": int(len(contact_keys)),
                "mapped_contact_residue_count": int(len(mapped_contact_keys)),
                "mapped_ratio": mapped_ratio,
                "mapping_identity_mean": mean_identity,
                "mapping_cov_source_mean": mean_cov_src,
                "mapping_cov_target_mean": mean_cov_tgt,
                "chain_pairing": "|".join(chain_pairs),
                "complex_contact_residues": _stringify_residue_keys(contact_keys),
                "pure_contact_residues": _stringify_residue_keys(mapped_contact_keys),
                "mapping_status": status,
            }
        )

    out_df = pd.DataFrame(out_rows).sort_values(["branch", "mapping_status", "record_id"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    out_df.to_parquet(out_csv.with_suffix(".parquet"), index=False)
    if errors:
        pd.DataFrame(errors).to_csv(out_csv.with_name(out_csv.stem + "_errors.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "input_rows": int(len(df)),
        "output_rows": int(len(out_df)),
        "error_rows": int(len(errors)),
        "complex_only_fallback_rows": int(complex_only_fallback_count),
        "mapping_status_counts": out_df["mapping_status"].value_counts().to_dict() if not out_df.empty else {},
        "output_csv": str(out_csv),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
