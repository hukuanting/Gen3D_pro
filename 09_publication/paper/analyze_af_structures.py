#!/usr/bin/env python
"""Analyze AlphaFold Server complex predictions for thesis-ready tables.

The script is intentionally deterministic and local-only. It reads AlphaFold
Server mmCIF/JSON outputs, computes geometry-based interface metrics, and writes
summary and detail tables under 09_publication/paper/analysis by default.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser
from Bio.PDB.SASA import ShrakeRupley


AA3 = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "SEC",
    "PYL",
}

DNA3 = {"DA", "DC", "DG", "DT", "DI", "QCK"}
RNA3 = {"A", "C", "G", "U", "I"}
NUCLEIC3 = DNA3 | RNA3
ION3 = {"K", "NA", "CL", "MG", "CA", "ZN", "MN", "FE", "CU", "CO", "NI"}

PROTEIN_DONORS = {
    "ARG": {"NE", "NH1", "NH2"},
    "ASN": {"ND2"},
    "GLN": {"NE2"},
    "HIS": {"ND1", "NE2"},
    "LYS": {"NZ"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TRP": {"NE1"},
    "TYR": {"OH"},
    "CYS": {"SG"},
}

PROTEIN_ACCEPTORS = {
    "ASN": {"OD1"},
    "ASP": {"OD1", "OD2"},
    "GLN": {"OE1"},
    "GLU": {"OE1", "OE2"},
    "HIS": {"ND1", "NE2"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
    "CYS": {"SG"},
}

DNA_DONORS = {
    "DA": {"N6"},
    "DC": {"N4"},
    "DG": {"N1", "N2"},
    "DT": {"N3"},
    "A": {"N6"},
    "C": {"N4"},
    "G": {"N1", "N2"},
    "U": {"N3"},
}

DNA_N_ACCEPTORS = {
    "DA": {"N1", "N3", "N7"},
    "DC": {"N3"},
    "DG": {"N3", "N7"},
    "DT": set(),
    "A": {"N1", "N3", "N7"},
    "C": {"N3"},
    "G": {"N3", "N7"},
    "U": set(),
}

PHOSPHATE_OXYGENS = {"OP1", "OP2", "O1P", "O2P"}
PROTEIN_POSITIVE = {
    "ARG": {"NE", "NH1", "NH2"},
    "HIS": {"ND1", "NE2"},
    "LYS": {"NZ"},
}
PROTEIN_NEGATIVE = {
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
}


@dataclass(frozen=True)
class AtomRecord:
    atom: object
    coord: np.ndarray
    chain_id: str
    resseq: int
    icode: str
    resname: str
    atom_name: str
    element: str
    category: str

    @property
    def residue_key(self) -> tuple[str, tuple[str, int, str], str]:
        return (self.chain_id, (" ", self.resseq, self.icode), self.resname)

    @property
    def residue_label(self) -> str:
        suffix = self.icode.strip()
        return f"{self.chain_id}:{self.resname}{self.resseq}{suffix}"

    @property
    def atom_label(self) -> str:
        return f"{self.residue_label}:{self.atom_name}"


def round_float(value: float | None, digits: int = 3) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return round(float(value), digits)


def classify_residue(resname: str) -> str:
    resname = resname.upper()
    if resname in AA3:
        return "protein"
    if resname in NUCLEIC3:
        return "nucleic_acid"
    if resname in ION3:
        return "ion"
    return "other"


def is_heavy_atom(atom) -> bool:
    element = (getattr(atom, "element", "") or "").upper().strip()
    atom_name = atom.get_name().strip().upper()
    return element != "H" and not atom_name.startswith("H")


def atom_records(model) -> list[AtomRecord]:
    records: list[AtomRecord] = []
    for chain in model:
        for residue in chain:
            resname = residue.get_resname().strip().upper()
            category = classify_residue(resname)
            hetflag, resseq, icode = residue.id
            for atom in residue:
                if not is_heavy_atom(atom):
                    continue
                records.append(
                    AtomRecord(
                        atom=atom,
                        coord=np.asarray(atom.get_coord(), dtype=float),
                        chain_id=chain.id,
                        resseq=int(resseq),
                        icode=str(icode),
                        resname=resname,
                        atom_name=atom.get_name().strip().upper(),
                        element=(getattr(atom, "element", "") or "").upper().strip(),
                        category=category,
                    )
                )
    return records


def residue_counts(records: Iterable[AtomRecord]) -> dict[str, int]:
    seen: dict[str, set[tuple[str, tuple[str, int, str], str]]] = {}
    for rec in records:
        seen.setdefault(rec.category, set()).add(rec.residue_key)
    return {key: len(value) for key, value in seen.items()}


def chain_categories(records: Iterable[AtomRecord]) -> dict[str, str]:
    by_chain: dict[str, list[str]] = {}
    for rec in records:
        by_chain.setdefault(rec.chain_id, []).append(rec.category)

    result = {}
    for chain_id, categories in by_chain.items():
        counts = pd.Series(categories).value_counts()
        result[chain_id] = str(counts.index[0])
    return result


def coords(records: list[AtomRecord]) -> np.ndarray:
    if not records:
        return np.zeros((0, 3), dtype=float)
    return np.vstack([rec.coord for rec in records])


def pairwise_hits(
    group1: list[AtomRecord],
    group2: list[AtomRecord],
    cutoff: float,
    chunk_size: int = 512,
) -> tuple[list[tuple[int, int, float]], float | None]:
    if not group1 or not group2:
        return [], None

    coords1 = coords(group1)
    coords2 = coords(group2)
    cutoff2 = cutoff * cutoff
    hits: list[tuple[int, int, float]] = []
    min_distance2: float | None = None

    for start in range(0, len(group1), chunk_size):
        stop = min(start + chunk_size, len(group1))
        diff = coords1[start:stop, None, :] - coords2[None, :, :]
        dist2 = np.einsum("ijk,ijk->ij", diff, diff)
        local_min = float(np.min(dist2))
        min_distance2 = local_min if min_distance2 is None else min(min_distance2, local_min)
        local_hits = np.argwhere(dist2 <= cutoff2)
        for local_i, j in local_hits:
            d = float(math.sqrt(dist2[local_i, j]))
            hits.append((start + int(local_i), int(j), d))

    min_distance = math.sqrt(min_distance2) if min_distance2 is not None else None
    return hits, min_distance


def residue_contact_rows(
    paper_id: str,
    model_index: int,
    interface: str,
    group1_label: str,
    group1: list[AtomRecord],
    group2_label: str,
    group2: list[AtomRecord],
    cutoff: float,
) -> tuple[list[dict], dict]:
    hits, min_distance = pairwise_hits(group1, group2, cutoff)
    per_residue_pair: dict[tuple, dict] = {}
    for i, j, dist in hits:
        left = group1[i]
        right = group2[j]
        key = (left.residue_key, right.residue_key)
        row = per_residue_pair.setdefault(
            key,
            {
                "paper_id": paper_id,
                "model_index": model_index,
                "interface": interface,
                "group1": group1_label,
                "group2": group2_label,
                "residue1": left.residue_label,
                "residue2": right.residue_label,
                "chain1": left.chain_id,
                "chain2": right.chain_id,
                "resname1": left.resname,
                "resname2": right.resname,
                "min_distance_A": dist,
                "atom_pair_count": 0,
                "cutoff_A": cutoff,
            },
        )
        row["atom_pair_count"] += 1
        if dist < row["min_distance_A"]:
            row["min_distance_A"] = dist

    rows = list(per_residue_pair.values())
    for row in rows:
        row["min_distance_A"] = round_float(row["min_distance_A"], 3)

    stats = {
        f"{interface}_atom_contact_pairs_{cutoff:g}A": len(hits),
        f"{interface}_residue_contact_pairs_{cutoff:g}A": len(rows),
        f"{interface}_min_distance_A": round_float(min_distance, 3),
        f"{interface}_group1_contact_residue_count": len(
            {row["residue1"] for row in rows}
        ),
        f"{interface}_group2_contact_residue_count": len(
            {row["residue2"] for row in rows}
        ),
    }
    return rows, stats


def is_donor(rec: AtomRecord) -> bool:
    if rec.category == "protein":
        if rec.atom_name == "N" and rec.resname != "PRO":
            return True
        return rec.atom_name in PROTEIN_DONORS.get(rec.resname, set())
    if rec.category == "nucleic_acid":
        return rec.atom_name in DNA_DONORS.get(rec.resname, set())
    return False


def is_acceptor(rec: AtomRecord) -> bool:
    if rec.category == "protein":
        if rec.atom_name in {"O", "OXT"}:
            return True
        return rec.atom_name in PROTEIN_ACCEPTORS.get(rec.resname, set())
    if rec.category == "nucleic_acid":
        if rec.element == "O":
            return True
        return rec.atom_name in DNA_N_ACCEPTORS.get(rec.resname, set())
    return False


def hydrogen_bond_rows(
    paper_id: str,
    model_index: int,
    interface: str,
    group1: list[AtomRecord],
    group2: list[AtomRecord],
    cutoff: float,
) -> tuple[list[dict], dict]:
    donors1 = [rec for rec in group1 if is_donor(rec)]
    acceptors1 = [rec for rec in group1 if is_acceptor(rec)]
    donors2 = [rec for rec in group2 if is_donor(rec)]
    acceptors2 = [rec for rec in group2 if is_acceptor(rec)]

    rows: list[dict] = []
    seen_atom_pairs: set[tuple[str, str]] = set()

    def add_hits(donors: list[AtomRecord], acceptors: list[AtomRecord]) -> None:
        hits, _ = pairwise_hits(donors, acceptors, cutoff)
        for i, j, dist in hits:
            donor = donors[i]
            acceptor = acceptors[j]
            unordered = tuple(sorted((donor.atom_label, acceptor.atom_label)))
            if unordered in seen_atom_pairs:
                continue
            seen_atom_pairs.add(unordered)
            rows.append(
                {
                    "paper_id": paper_id,
                    "model_index": model_index,
                    "interface": interface,
                    "donor_atom": donor.atom_label,
                    "acceptor_atom": acceptor.atom_label,
                    "donor_residue": donor.residue_label,
                    "acceptor_residue": acceptor.residue_label,
                    "donor_chain": donor.chain_id,
                    "acceptor_chain": acceptor.chain_id,
                    "distance_A": round_float(dist, 3),
                    "cutoff_A": cutoff,
                    "note": "heavy-atom donor/acceptor distance; no H-angle filter",
                }
            )

    add_hits(donors1, acceptors2)
    add_hits(donors2, acceptors1)

    residue_pairs = {
        tuple(sorted((row["donor_residue"], row["acceptor_residue"]))) for row in rows
    }
    stats = {
        f"{interface}_potential_hbond_atom_pairs_{cutoff:g}A": len(rows),
        f"{interface}_potential_hbond_residue_pairs_{cutoff:g}A": len(residue_pairs),
    }
    return rows, stats


def is_positive_atom(rec: AtomRecord) -> bool:
    return (
        rec.category == "protein"
        and rec.atom_name in PROTEIN_POSITIVE.get(rec.resname, set())
    )


def is_negative_atom(rec: AtomRecord) -> bool:
    if rec.category == "protein":
        return rec.atom_name in PROTEIN_NEGATIVE.get(rec.resname, set())
    if rec.category == "nucleic_acid":
        return rec.atom_name in PHOSPHATE_OXYGENS
    return False


def salt_bridge_rows(
    paper_id: str,
    model_index: int,
    interface: str,
    group1: list[AtomRecord],
    group2: list[AtomRecord],
    cutoff: float,
) -> tuple[list[dict], dict]:
    positives1 = [rec for rec in group1 if is_positive_atom(rec)]
    negatives1 = [rec for rec in group1 if is_negative_atom(rec)]
    positives2 = [rec for rec in group2 if is_positive_atom(rec)]
    negatives2 = [rec for rec in group2 if is_negative_atom(rec)]
    rows: list[dict] = []
    seen_atom_pairs: set[tuple[str, str]] = set()

    def add_hits(positives: list[AtomRecord], negatives: list[AtomRecord]) -> None:
        hits, _ = pairwise_hits(positives, negatives, cutoff)
        for i, j, dist in hits:
            pos = positives[i]
            neg = negatives[j]
            unordered = tuple(sorted((pos.atom_label, neg.atom_label)))
            if unordered in seen_atom_pairs:
                continue
            seen_atom_pairs.add(unordered)
            rows.append(
                {
                    "paper_id": paper_id,
                    "model_index": model_index,
                    "interface": interface,
                    "positive_atom": pos.atom_label,
                    "negative_atom": neg.atom_label,
                    "positive_residue": pos.residue_label,
                    "negative_residue": neg.residue_label,
                    "positive_chain": pos.chain_id,
                    "negative_chain": neg.chain_id,
                    "distance_A": round_float(dist, 3),
                    "cutoff_A": cutoff,
                }
            )

    add_hits(positives1, negatives2)
    add_hits(positives2, negatives1)
    residue_pairs = {
        tuple(sorted((row["positive_residue"], row["negative_residue"])))
        for row in rows
    }
    stats = {
        f"{interface}_salt_bridge_atom_pairs_{cutoff:g}A": len(rows),
        f"{interface}_salt_bridge_residue_pairs_{cutoff:g}A": len(residue_pairs),
    }
    return rows, stats


def ion_contact_rows(
    paper_id: str,
    model_index: int,
    ions: list[AtomRecord],
    nucleic_acids: list[AtomRecord],
    cutoff: float,
) -> tuple[list[dict], dict]:
    dna_acceptor_or_o6 = [
        rec
        for rec in nucleic_acids
        if rec.atom_name in PHOSPHATE_OXYGENS or rec.atom_name == "O6"
    ]
    hits, _ = pairwise_hits(ions, dna_acceptor_or_o6, cutoff)
    rows = []
    for i, j, dist in hits:
        ion = ions[i]
        dna = dna_acceptor_or_o6[j]
        rows.append(
            {
                "paper_id": paper_id,
                "model_index": model_index,
                "ion": ion.resname,
                "ion_atom": ion.atom_label,
                "dna_atom": dna.atom_label,
                "dna_residue": dna.residue_label,
                "distance_A": round_float(dist, 3),
                "cutoff_A": cutoff,
            }
        )
    stats = {
        f"ion_dna_atom_contacts_{cutoff:g}A": len(rows),
        f"k_dna_atom_contacts_{cutoff:g}A": sum(1 for row in rows if row["ion"] == "K"),
        f"na_dna_atom_contacts_{cutoff:g}A": sum(1 for row in rows if row["ion"] == "NA"),
        f"cl_dna_atom_contacts_{cutoff:g}A": sum(1 for row in rows if row["ion"] == "CL"),
    }
    return rows, stats


def clone_selected(structure, keep_residue: Callable[[object], bool]):
    selected = copy.deepcopy(structure)
    for model in selected:
        for chain in list(model):
            for residue in list(chain):
                if not keep_residue(residue):
                    chain.detach_child(residue.id)
            if len(chain) == 0:
                model.detach_child(chain.id)
    return selected


def sasa_total(structure, n_points: int, probe_radius: float) -> float:
    if not any(True for _ in structure.get_atoms()):
        return 0.0
    sr = ShrakeRupley(n_points=n_points, probe_radius=probe_radius)
    sr.compute(structure, level="S")
    return float(getattr(structure, "sasa", 0.0))


def sasa_metrics(structure, n_points: int, probe_radius: float) -> dict[str, float | None]:
    protein = lambda res: classify_residue(res.get_resname().strip().upper()) == "protein"
    nucleic = lambda res: classify_residue(res.get_resname().strip().upper()) == "nucleic_acid"
    polymer = lambda res: classify_residue(res.get_resname().strip().upper()) in {
        "protein",
        "nucleic_acid",
    }

    protein_sasa = sasa_total(clone_selected(structure, protein), n_points, probe_radius)
    nucleic_sasa = sasa_total(clone_selected(structure, nucleic), n_points, probe_radius)
    complex_sasa = sasa_total(clone_selected(structure, polymer), n_points, probe_radius)
    buried = protein_sasa + nucleic_sasa - complex_sasa

    return {
        "protein_free_sasa_A2": round_float(protein_sasa, 2),
        "dna_free_sasa_A2": round_float(nucleic_sasa, 2),
        "protein_dna_complex_sasa_A2": round_float(complex_sasa, 2),
        "protein_dna_buried_sasa_A2": round_float(buried, 2),
        "protein_dna_interface_area_A2": round_float(buried / 2.0, 2),
        "sasa_probe_radius_A": probe_radius,
        "sasa_points_per_atom": n_points,
    }


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def chain_order_from_tokens(full_data: dict, categories: dict[str, str]) -> list[str]:
    order: list[str] = []
    for chain_id in full_data.get("token_chain_ids", []):
        if chain_id not in order:
            order.append(chain_id)
    if not order:
        order = sorted(categories)
    return order


def cross_matrix_stats(
    matrix: list,
    chain_order: list[str],
    group1_chains: set[str],
    group2_chains: set[str],
) -> dict[str, float | int | None]:
    if not matrix:
        return {"mean": None, "min": None, "max": None, "ge_0_5": None}
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2:
        return {"mean": None, "min": None, "max": None, "ge_0_5": None}
    idx1 = [i for i, chain in enumerate(chain_order) if chain in group1_chains]
    idx2 = [i for i, chain in enumerate(chain_order) if chain in group2_chains]
    if not idx1 or not idx2:
        return {"mean": None, "min": None, "max": None, "ge_0_5": None}
    values = np.concatenate(
        [
            arr[np.ix_(idx1, idx2)].ravel(),
            arr[np.ix_(idx2, idx1)].ravel(),
        ]
    )
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return {"mean": None, "min": None, "max": None, "ge_0_5": None}
    return {
        "mean": round_float(float(np.mean(values)), 3),
        "min": round_float(float(np.min(values)), 3),
        "max": round_float(float(np.max(values)), 3),
        "ge_0_5": int(np.sum(values >= 0.5)),
    }


def token_cross_stats(full_data: dict, protein_chains: set[str], dna_chains: set[str]) -> dict:
    chain_order = list(full_data.get("token_chain_ids", []))
    stats = {}
    pae_stats = cross_matrix_stats(full_data.get("pae", []), chain_order, protein_chains, dna_chains)
    contact_stats = cross_matrix_stats(
        full_data.get("contact_probs", []), chain_order, protein_chains, dna_chains
    )
    stats.update(
        {
            "protein_dna_pae_mean_A": pae_stats["mean"],
            "protein_dna_pae_min_A": pae_stats["min"],
            "protein_dna_pae_max_A": pae_stats["max"],
            "af_contact_prob_protein_dna_mean": contact_stats["mean"],
            "af_contact_prob_protein_dna_max": contact_stats["max"],
            "af_contact_prob_protein_dna_pairs_ge_0_5": contact_stats["ge_0_5"],
        }
    )
    atom_chain_ids = full_data.get("atom_chain_ids", [])
    atom_plddts = full_data.get("atom_plddts", [])
    if atom_chain_ids and atom_plddts and len(atom_chain_ids) == len(atom_plddts):
        plddt = np.asarray(atom_plddts, dtype=float)
        protein_mask = np.asarray([chain in protein_chains for chain in atom_chain_ids])
        dna_mask = np.asarray([chain in dna_chains for chain in atom_chain_ids])
        stats["mean_atom_plddt"] = round_float(float(np.mean(plddt)), 2)
        stats["protein_mean_atom_plddt"] = (
            round_float(float(np.mean(plddt[protein_mask])), 2)
            if np.any(protein_mask)
            else None
        )
        stats["dna_mean_atom_plddt"] = (
            round_float(float(np.mean(plddt[dna_mask])), 2) if np.any(dna_mask) else None
        )
    return stats


def chain_pair_confidence_stats(
    summary: dict,
    chain_order: list[str],
    protein_chains: set[str],
    dna_chains: set[str],
) -> dict:
    result = {}
    for json_key, prefix in [
        ("chain_pair_iptm", "chain_pair_iptm_protein_dna"),
        ("chain_pair_pae_min", "chain_pair_pae_min_protein_dna"),
    ]:
        stats = cross_matrix_stats(summary.get(json_key, []), chain_order, protein_chains, dna_chains)
        result[f"{prefix}_mean"] = stats["mean"]
        result[f"{prefix}_min"] = stats["min"]
        result[f"{prefix}_max"] = stats["max"]
    return result


def summarize_job_request(job_request_path: Path) -> dict:
    data = load_json(job_request_path)
    if isinstance(data, list) and data:
        data = data[0]
    sequences = data.get("sequences", []) if isinstance(data, dict) else []
    proteins = []
    dnas = []
    ions = []
    for item in sequences:
        if "proteinChain" in item:
            seq = item["proteinChain"].get("sequence", "")
            count = int(item["proteinChain"].get("count", 1))
            proteins.extend([seq] * count)
        elif "dnaSequence" in item:
            seq = item["dnaSequence"].get("sequence", "")
            count = int(item["dnaSequence"].get("count", 1))
            dnas.extend([seq] * count)
        elif "ion" in item:
            ion = item["ion"].get("ion", "")
            count = int(item["ion"].get("count", 1))
            ions.extend([ion] * count)
    ion_counts = pd.Series(ions).value_counts().to_dict() if ions else {}
    ion_formula = ";".join(
        f"{ion}:{count}" for ion, count in sorted(ion_counts.items())
    )
    return {
        "job_name": data.get("name") if isinstance(data, dict) else job_request_path.parent.name,
        "protein_chain_count_requested": len(proteins),
        "protein_lengths_requested": ";".join(str(len(seq)) for seq in proteins),
        "aptamer_sequence": ";".join(dnas),
        "aptamer_length": sum(len(seq) for seq in dnas),
        "ion_formula_requested": ion_formula,
    }


def natural_model_index(path: Path) -> int:
    match = re.search(r"_model_(\d+)\.cif$", path.name)
    if not match:
        raise ValueError(f"Cannot extract model index from {path}")
    return int(match.group(1))


def analyze_model(
    paper_dir: Path,
    cif_path: Path,
    args: argparse.Namespace,
) -> tuple[dict, dict[str, list[dict]]]:
    paper_id = paper_dir.name
    model_index = natural_model_index(cif_path)
    prefix = f"fold_{paper_id}_"
    summary_path = paper_dir / f"{prefix}summary_confidences_{model_index}.json"
    full_data_path = paper_dir / f"{prefix}full_data_{model_index}.json"

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(f"{paper_id}_model_{model_index}", str(cif_path))
    model = next(structure.get_models())
    records = atom_records(model)
    categories = chain_categories(records)

    proteins = [rec for rec in records if rec.category == "protein"]
    nucleic_acids = [rec for rec in records if rec.category == "nucleic_acid"]
    ions = [rec for rec in records if rec.category == "ion"]
    protein_chains = {chain for chain, cat in categories.items() if cat == "protein"}
    dna_chains = {chain for chain, cat in categories.items() if cat == "nucleic_acid"}

    contact_detail_rows: list[dict] = []
    hbond_detail_rows: list[dict] = []
    salt_detail_rows: list[dict] = []
    ion_detail_rows: list[dict] = []

    row: dict = {
        "paper_id": paper_id,
        "model_index": model_index,
        "cif_file": str(cif_path),
        "chain_ids": ",".join(sorted(categories)),
        "protein_chains": ",".join(sorted(protein_chains)),
        "dna_chains": ",".join(sorted(dna_chains)),
        "ion_chains": ",".join(sorted(chain for chain, cat in categories.items() if cat == "ion")),
        "atom_count": len(records),
        "protein_atom_count": len(proteins),
        "dna_atom_count": len(nucleic_acids),
        "ion_atom_count": len(ions),
    }
    counts = residue_counts(records)
    row.update(
        {
            "protein_residue_count": counts.get("protein", 0),
            "dna_residue_count": counts.get("nucleic_acid", 0),
            "ion_count": counts.get("ion", 0),
        }
    )

    pd_contacts, pd_stats = residue_contact_rows(
        paper_id,
        model_index,
        "protein_dna",
        "protein",
        proteins,
        "dna",
        nucleic_acids,
        args.contact_cutoff,
    )
    contact_detail_rows.extend(pd_contacts)
    row.update(pd_stats)

    protein_chains_sorted = sorted(protein_chains)
    if len(protein_chains_sorted) >= 2:
        first_chain_records = [rec for rec in proteins if rec.chain_id == protein_chains_sorted[0]]
        other_chain_records = [rec for rec in proteins if rec.chain_id != protein_chains_sorted[0]]
        pp_contacts, pp_stats = residue_contact_rows(
            paper_id,
            model_index,
            "protein_protein",
            protein_chains_sorted[0],
            first_chain_records,
            "+".join(protein_chains_sorted[1:]),
            other_chain_records,
            args.contact_cutoff,
        )
        contact_detail_rows.extend(pp_contacts)
        row.update(pp_stats)

    pd_hbonds, pd_hbond_stats = hydrogen_bond_rows(
        paper_id,
        model_index,
        "protein_dna",
        proteins,
        nucleic_acids,
        args.hbond_cutoff,
    )
    hbond_detail_rows.extend(pd_hbonds)
    row.update(pd_hbond_stats)

    pd_salts, pd_salt_stats = salt_bridge_rows(
        paper_id,
        model_index,
        "protein_dna",
        proteins,
        nucleic_acids,
        args.salt_bridge_cutoff,
    )
    salt_detail_rows.extend(pd_salts)
    row.update(pd_salt_stats)

    if len(protein_chains_sorted) >= 2:
        first_chain_records = [rec for rec in proteins if rec.chain_id == protein_chains_sorted[0]]
        other_chain_records = [rec for rec in proteins if rec.chain_id != protein_chains_sorted[0]]
        pp_salts, pp_salt_stats = salt_bridge_rows(
            paper_id,
            model_index,
            "protein_protein",
            first_chain_records,
            other_chain_records,
            args.salt_bridge_cutoff,
        )
        salt_detail_rows.extend(pp_salts)
        row.update(pp_salt_stats)

    ion_rows, ion_stats = ion_contact_rows(
        paper_id,
        model_index,
        ions,
        nucleic_acids,
        args.ion_cutoff,
    )
    ion_detail_rows.extend(ion_rows)
    row.update(ion_stats)

    row.update(sasa_metrics(structure, args.sasa_points, args.sasa_probe_radius))

    summary = load_json(summary_path)
    for key in ["iptm", "ptm", "ranking_score", "fraction_disordered", "has_clash"]:
        row[key] = round_float(summary.get(key), 4) if key in summary else None

    full_data = load_json(full_data_path)
    token_chain_order = chain_order_from_tokens(full_data, categories)
    row.update(token_cross_stats(full_data, protein_chains, dna_chains))
    row.update(
        chain_pair_confidence_stats(summary, token_chain_order, protein_chains, dna_chains)
    )

    detail = {
        "contacts": contact_detail_rows,
        "hydrogen_bonds": hbond_detail_rows,
        "salt_bridges": salt_detail_rows,
        "ion_contacts": ion_detail_rows,
    }
    return row, detail


def write_methods_note(output_dir: Path, args: argparse.Namespace) -> None:
    if getattr(args, "model_index", None) is not None:
        model_scope = ", ".join(str(index) for index in args.model_index)
        scope_note = f"Analysis scope: only model index {model_scope} was analyzed."
        primary_table_note = (
            "Primary table: `structure_prediction_model0_concise.csv` contains one concise row per `paper_*` job."
        )
    else:
        scope_note = "Analysis scope: all AlphaFold Server model CIF files were analyzed."
        primary_table_note = (
            "Primary table: `structure_prediction_metrics_top_models.csv` selects the highest\n"
            "`ranking_score` model for each `paper_*` job. `structure_prediction_metrics_all_models.csv`\n"
            "keeps all five models per job for uncertainty/rank comparison."
        )
    note = f"""# Structure Prediction Interface Metrics

Input: AlphaFold Server mmCIF files matching `paper_*/fold_*_model_*.cif`, paired
with `summary_confidences_*.json` and `full_data_*.json`.

{scope_note}

Metrics:
- Heavy-atom contacts: residue pairs with any heavy atom distance <= {args.contact_cutoff:g} A.
- Potential hydrogen bonds: donor/acceptor heavy atom distance <= {args.hbond_cutoff:g} A. AlphaFold Server outputs do not contain hydrogens, so these are geometry-screened potential H-bonds without D-H-A angle filtering.
- Salt bridges / ionic contacts: Lys/Arg/His side-chain N atoms to Asp/Glu side-chain O atoms or DNA phosphate O atoms within <= {args.salt_bridge_cutoff:g} A.
- SASA and buried SASA: Shrake-Rupley SASA with probe radius {args.sasa_probe_radius:g} A and {args.sasa_points} surface points per atom. Protein-DNA buried SASA = SASA(protein alone) + SASA(DNA alone) - SASA(protein+DNA complex); interface area = buried SASA / 2.
- Confidence: `iptm`, `ptm`, `ranking_score`, `fraction_disordered`, `has_clash`, PAE, contact probabilities, and atom pLDDT are copied or summarized from AlphaFold Server JSON outputs.

{primary_table_note}

References for methods:
- Abramson J. et al. Accurate structure prediction of biomolecular interactions with AlphaFold 3. Nature 630, 493-500 (2024).
- Lee B. and Richards F.M. The interpretation of protein structures: estimation of static accessibility. J Mol Biol 55, 379-400 (1971).
- Shrake A. and Rupley J.A. Environment and exposure to solvent of protein atoms. J Mol Biol 79, 351-371 (1973).
- Mitternacht S. FreeSASA: An open source C library for solvent accessible surface area calculations. F1000Research 5, 189 (2016).
"""
    (output_dir / "README_structure_prediction_metrics.md").write_text(
        note, encoding="utf-8"
    )


def write_latex_table(top_df: pd.DataFrame, output_dir: Path) -> None:
    table_cols = [
        "paper_id",
        "model_index",
        "ranking_score",
        "iptm",
        "ptm",
        "mean_atom_plddt",
        "protein_dna_residue_contact_pairs_5A",
        "protein_dna_potential_hbond_atom_pairs_3.5A",
        "protein_dna_salt_bridge_atom_pairs_4A",
        "protein_dna_buried_sasa_A2",
        "protein_dna_pae_mean_A",
    ]
    available = [col for col in table_cols if col in top_df.columns]
    latex_df = top_df[available].copy()
    rename = {
        "paper_id": "Case",
        "model_index": "Model",
        "ranking_score": "Rank score",
        "iptm": "ipTM",
        "ptm": "pTM",
        "mean_atom_plddt": "mean pLDDT",
        "protein_dna_residue_contact_pairs_5A": "Contacts",
        "protein_dna_potential_hbond_atom_pairs_3.5A": "Pot. H-bonds",
        "protein_dna_salt_bridge_atom_pairs_4A": "Salt bridges",
        "protein_dna_buried_sasa_A2": "Buried SASA (\\AA$^2$)",
        "protein_dna_pae_mean_A": "mean PAE (\\AA)",
    }
    latex_df = latex_df.rename(columns=rename)
    headers = list(latex_df.columns)
    align = "l" + "r" * (len(headers) - 1)

    def fmt(value) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value).replace("_", "\\_")

    lines = [f"\\begin{{tabular}}{{{align}}}", "\\hline"]
    lines.append(" & ".join(headers) + " \\\\")
    lines.append("\\hline")
    for _, record in latex_df.iterrows():
        lines.append(" & ".join(fmt(record[col]) for col in headers) + " \\\\")
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    content = "\n".join(lines) + "\n"
    wrapped = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{AlphaFold Server predicted protein--aptamer interface metrics.}\n"
        "\\label{tab:alphafold_interface_metrics}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        + content
        + "}\n"
        + "\\end{table}\n"
    )
    (output_dir / "structure_prediction_top_models_table.tex").write_text(
        wrapped, encoding="utf-8"
    )


def concise_columns(df: pd.DataFrame) -> list[str]:
    columns = [
        "paper_id",
        "model_index",
        "aptamer_length",
        "ranking_score",
        "iptm",
        "ptm",
        "mean_atom_plddt",
        "protein_dna_residue_contact_pairs_5A",
        "protein_dna_potential_hbond_atom_pairs_3.5A",
        "protein_dna_salt_bridge_atom_pairs_4A",
        "protein_dna_buried_sasa_A2",
        "protein_dna_pae_mean_A",
        "fraction_disordered",
        "has_clash",
    ]
    return [column for column in columns if column in df.columns]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate contacts, potential H-bonds, salt bridges, and buried SASA for AlphaFold Server structures."
    )
    parser.add_argument("--input", type=Path, default=Path("09_publication/paper"))
    parser.add_argument("--output", type=Path, default=Path("09_publication/paper") / "analysis")
    parser.add_argument("--contact-cutoff", type=float, default=5.0)
    parser.add_argument("--hbond-cutoff", type=float, default=3.5)
    parser.add_argument("--salt-bridge-cutoff", type=float, default=4.0)
    parser.add_argument("--ion-cutoff", type=float, default=4.0)
    parser.add_argument("--sasa-probe-radius", type=float, default=1.4)
    parser.add_argument("--sasa-points", type=int, default=200)
    parser.add_argument(
        "--model-index",
        type=int,
        action="append",
        default=None,
        help="Restrict analysis to one or more model indexes, e.g. --model-index 0.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Write only a concise summary table, Excel sheet, LaTeX table, and README.",
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    paper_dirs = sorted(
        [path for path in args.input.glob("paper_*") if path.is_dir()],
        key=lambda path: int(path.name.split("_")[-1]) if path.name.split("_")[-1].isdigit() else path.name,
    )

    summary_rows: list[dict] = []
    contact_rows: list[dict] = []
    hbond_rows: list[dict] = []
    salt_rows: list[dict] = []
    ion_rows: list[dict] = []

    for paper_dir in paper_dirs:
        job_meta = summarize_job_request(paper_dir / f"fold_{paper_dir.name}_job_request.json")
        model_files = sorted(paper_dir.glob(f"fold_{paper_dir.name}_model_*.cif"), key=natural_model_index)
        if args.model_index is not None:
            allowed_model_indexes = set(args.model_index)
            model_files = [
                path
                for path in model_files
                if natural_model_index(path) in allowed_model_indexes
            ]
        for cif_path in model_files:
            print(f"Analyzing {cif_path}")
            row, detail = analyze_model(paper_dir, cif_path, args)
            row.update(job_meta)
            summary_rows.append(row)
            contact_rows.extend(detail["contacts"])
            hbond_rows.extend(detail["hydrogen_bonds"])
            salt_rows.extend(detail["salt_bridges"])
            ion_rows.extend(detail["ion_contacts"])

    all_df = pd.DataFrame(summary_rows).sort_values(["paper_id", "model_index"])
    if all_df.empty:
        raise SystemExit("No AlphaFold model CIF files were found.")

    top_df = (
        all_df.sort_values(["paper_id", "ranking_score", "model_index"], ascending=[True, False, True])
        .groupby("paper_id", as_index=False)
        .head(1)
        .sort_values("paper_id")
    )

    if args.summary_only:
        concise_df = top_df[concise_columns(top_df)].copy()
        concise_path = args.output / "structure_prediction_model0_concise.csv"
        xlsx_path = args.output / "structure_prediction_model0_concise.xlsx"
        concise_df.to_csv(concise_path, index=False)
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            concise_df.to_excel(writer, sheet_name="model0_summary", index=False)
        write_latex_table(concise_df, args.output)
        write_methods_note(args.output, args)
        print(f"Wrote {concise_path}")
        print(f"Wrote {xlsx_path}")
        print(f"Wrote {args.output / 'structure_prediction_top_models_table.tex'}")
        return

    all_path = args.output / "structure_prediction_metrics_all_models.csv"
    top_path = args.output / "structure_prediction_metrics_top_models.csv"
    all_df.to_csv(all_path, index=False)
    top_df.to_csv(top_path, index=False)
    pd.DataFrame(contact_rows).to_csv(args.output / "interface_contacts_detailed.csv", index=False)
    pd.DataFrame(hbond_rows).to_csv(args.output / "hydrogen_bonds_detailed.csv", index=False)
    pd.DataFrame(salt_rows).to_csv(args.output / "salt_bridges_detailed.csv", index=False)
    pd.DataFrame(ion_rows).to_csv(args.output / "ion_contacts_detailed.csv", index=False)

    xlsx_path = args.output / "structure_prediction_metrics.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        all_df.to_excel(writer, sheet_name="all_models", index=False)
        top_df.to_excel(writer, sheet_name="top_models", index=False)
        pd.DataFrame(contact_rows).to_excel(writer, sheet_name="contacts", index=False)
        pd.DataFrame(hbond_rows).to_excel(writer, sheet_name="h_bonds", index=False)
        pd.DataFrame(salt_rows).to_excel(writer, sheet_name="salt_bridges", index=False)
        pd.DataFrame(ion_rows).to_excel(writer, sheet_name="ion_contacts", index=False)

    write_latex_table(top_df, args.output)
    write_methods_note(args.output, args)
    print(f"Wrote {all_path}")
    print(f"Wrote {top_path}")
    print(f"Wrote {xlsx_path}")


if __name__ == "__main__":
    main()
