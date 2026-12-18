import argparse
import logging
import gc
import json
import math
import os
import random
import re
import pickle
import shutil
import sys
import types
import copy
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Optional, List

import numpy as np
import pandas as pd
import torch
try:
    from scipy.spatial.distance import pdist as _pdist
    from scipy.spatial.distance import cdist as _cdist
    from scipy.spatial import cKDTree as _cKDTree
except Exception:
    _pdist = None
    _cdist = None
    _cKDTree = None

# Some Windows enterprise policies block Bio.PDB.ccealign DLL loading.
# This pipeline does not use CEAlign; provide a stub to keep Bio.PDB importable.
if "Bio.PDB.ccealign" not in sys.modules:
    _ccealign_stub = types.ModuleType("Bio.PDB.ccealign")

    def _run_cealign_stub(*args, **kwargs):
        raise RuntimeError("Bio.PDB.ccealign is unavailable in this environment.")

    _ccealign_stub.run_cealign = _run_cealign_stub
    sys.modules["Bio.PDB.ccealign"] = _ccealign_stub

from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.NeighborSearch import NeighborSearch
from Bio.PDB.PDBIO import PDBIO, Select
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.Structure import Structure
from Bio.PDB.Model import Model
from Bio.PDB.Chain import Chain
from Bio.Align import PairwiseAligner

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.archive.config import load_config
from scripts.archive.reader import iter_structure_files, parse_structure, structure_id

PHYSICS_IMPORT_ERRORS = []
calculate_electrostatics = None
calculate_hydrophobicity = None
run_freesasa = None
process_pqr_file = None
detect_pockets = None
PDBFIXER_AVAILABLE = False
PDBFixer = None
PDBFile = None
# Force OpenMM to use CPU to avoid CUDA crashes on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OPENMM_DEFAULT_PLATFORM", "CPU")
try:
    from scripts.feature_extraction.calculate_electric import calculate_electrostatics
except Exception as e:
    PHYSICS_IMPORT_ERRORS.append(f"calculate_electric:{type(e).__name__}:{e}")
try:
    from scripts.feature_extraction.calculate_hydrophobicity import calculate_hydrophobicity
except Exception as e:
    PHYSICS_IMPORT_ERRORS.append(f"calculate_hydrophobicity:{type(e).__name__}:{e}")
try:
    from scripts.feature_extraction.calculate_sas import run_freesasa
except Exception as e:
    PHYSICS_IMPORT_ERRORS.append(f"calculate_sas:{type(e).__name__}:{e}")
try:
    from scripts.feature_extraction.calculate_hydrogenbond import process_pqr_file
except Exception as e:
    PHYSICS_IMPORT_ERRORS.append(f"calculate_hydrogenbond:{type(e).__name__}:{e}")
try:
    from scripts.feature_extraction.calculate_pocket import detect_pockets
except Exception as e:
    PHYSICS_IMPORT_ERRORS.append(f"calculate_pocket:{type(e).__name__}:{e}")
try:
    from pdbfixer import PDBFixer
    from openmm.app import PDBFile
    PDBFIXER_AVAILABLE = True
except Exception as e:
    PHYSICS_IMPORT_ERRORS.append(f"pdbfixer:{type(e).__name__}:{e}")


DNA_NAMES = {"DA", "DT", "DC", "DG", "DI", "T"}
RNA_NAMES = {"U", "DU", "RU"}
DNA_STRICT = {"A", "T", "C", "G"}
DNA_BASES = ["A", "C", "G", "T", "N"]
DNA_BASE_INDEX = {b: i for i, b in enumerate(DNA_BASES)}
DNA_PHOSPHATE_ATOMS = {"P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P", "O5P"}
DNA_SUGAR_ATOMS = {
    "C1'",
    "C2'",
    "C3'",
    "C4'",
    "C5'",
    "O2'",
    "O3'",
    "O4'",
    "O5'",
    "C1*",
    "C2*",
    "C3*",
    "C4*",
    "C5*",
    "O2*",
    "O3*",
    "O4*",
    "O5*",
}
DNA_BACKBONE_ATOMS = DNA_PHOSPHATE_ATOMS | DNA_SUGAR_ATOMS
PROTEIN_BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
AA_3 = [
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
]
AA_INDEX = {a: i for i, a in enumerate(AA_3)}

_PAIRWISE_ALIGNER = None


def _get_pairwise_aligner() -> PairwiseAligner:
    global _PAIRWISE_ALIGNER
    if _PAIRWISE_ALIGNER is None:
        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 2
        aligner.mismatch_score = -1
        aligner.open_gap_score = -2
        aligner.extend_gap_score = -0.5
        # Avoid exploding alignment counts on repetitive sequences.
        if hasattr(aligner, "max_number_of_alignments"):
            aligner.max_number_of_alignments = 1
        _PAIRWISE_ALIGNER = aligner
    return _PAIRWISE_ALIGNER

CHARGE = {
    "ARG": +1.0,
    "LYS": +1.0,
    "HIS": +0.5,
    "ASP": -1.0,
    "GLU": -1.0,
}
HYDRO = {
    "ILE": 4.5,
    "VAL": 4.2,
    "LEU": 3.8,
    "PHE": 2.8,
    "CYS": 2.5,
    "MET": 1.9,
    "ALA": 1.8,
    "GLY": -0.4,
    "THR": -0.7,
    "SER": -0.8,
    "TRP": -0.9,
    "TYR": -1.3,
    "PRO": -1.6,
    "HIS": -3.2,
    "GLU": -3.5,
    "GLN": -3.5,
    "ASP": -3.5,
    "ASN": -3.5,
    "LYS": -3.9,
    "ARG": -4.5,
}
DONOR_SET = {"ARG", "LYS", "HIS", "SER", "THR", "TYR", "TRP", "ASN", "GLN"}
ACCEPTOR_SET = {"ASP", "GLU", "HIS", "SER", "THR", "TYR", "ASN", "GLN"}
AROMATIC_SET = {"PHE", "TYR", "TRP", "HIS"}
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
}


class _ProteinOnlySelect(Select):
    def accept_residue(self, residue):
        return 1 if _is_aa_res(residue) else 0

    def accept_atom(self, atom):
        # Resolve alternate locations deterministically to reduce downstream
        # pdb2pqr failures from multiple occupancies.
        if atom.is_disordered():
            alt = str(atom.get_altloc()).strip()
            if alt in {"", "A", "1"}:
                return 1
            return 0
        return 1


def _safe_token(s: str) -> str:
    x = re.sub(r"[^A-Za-z0-9]+", "X", str(s))
    x = x.strip("X")
    return x if x else "X"


def _log(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(msg, flush=True)


def _silence_external_loggers() -> None:
    for name in [
        "scripts.feature_extraction.calculate_electric",
        "scripts.feature_extraction.calculate_hydrophobicity",
        "scripts.feature_extraction.calculate_hydrogenbond",
        "scripts.feature_extraction.calculate_sas",
        "scripts.feature_extraction.calculate_pocket",
    ]:
        logging.getLogger(name).setLevel(logging.CRITICAL)


def _is_dna_res(res) -> bool:
    n = res.get_resname().strip().upper()
    if len(n) == 2 and n[0] == "D" and n[1] in {"A", "T", "C", "G", "I"}:
        return True
    if n in {"A", "C", "G", "T"}:
        atom_names = {a.get_name().strip().upper() for a in res.get_atoms()}
        if "O2'" in atom_names or "O2*" in atom_names:
            return False
        if n == "T":
            return True
        return "P" in atom_names and ("C2'" in atom_names or "C2*" in atom_names)
    return n in DNA_NAMES


def _is_rna_res(res) -> bool:
    n = res.get_resname().strip().upper()
    if n in RNA_NAMES:
        return True
    if n in {"A", "C", "G", "U"}:
        atom_names = {a.get_name().strip().upper() for a in res.get_atoms()}
        return "O2'" in atom_names or "O2*" in atom_names or n == "U"
    if len(n) == 2 and n[1] == "U" and n[0] in {"D", "R"}:
        return True
    return False


def _is_aa_res(res) -> bool:
    return res.get_resname().strip().upper() in AA_INDEX


def _is_protein_like_res(res) -> bool:
    if _is_aa_res(res):
        return True
    if _is_dna_res(res) or _is_rna_res(res):
        return False
    # Heuristic: protein-like residues typically contain backbone atoms.
    if "CA" in res and "N" in res and "C" in res:
        return True
    return False


def _collect_residue_atoms(chain, pred):
    atoms = []
    residues = []
    for res in chain:
        if pred(res):
            residues.append(res)
            for atom in res.get_atoms():
                atoms.append(atom)
    return residues, atoms


def _build_protein_model_from_keys(model, selected_keys: set):
    """
    Build a protein-only model containing only residues whose (chain_id, resseq) are in selected_keys.
    """
    struct = Structure("protein_local")
    new_model = Model(0)
    struct.add(new_model)
    for ch in model.get_chains():
        kept = [res for res in ch if _is_aa_res(res) and (ch.id, int(res.id[1])) in selected_keys]
        if not kept:
            continue
        new_chain = Chain(ch.id)
        for res in kept:
            new_chain.add(res.copy())
        if len(new_chain):
            new_model.add(new_chain)
    return new_model


def _select_local_protein_keys(
    model,
    radius: float,
    buffer_radius: float,
    min_fragment_len: int,
    min_total_res: int,
    fragment_pad: int,
):
    """
    Select protein residues local to DNA using distance-based shell + contiguous fragments.
    Returns (selected_keys, error_msg).
    """
    def _is_h(atom):
        el = getattr(atom, "element", None)
        if el:
            return str(el).upper().startswith("H")
        name = atom.get_name()
        return bool(name) and name[0].upper() == "H"

    dna_coords = []
    for ch in model.get_chains():
        _, atoms = _collect_residue_atoms(ch, _is_dna_res)
        for a in atoms:
            if not _is_h(a):
                dna_coords.append(a.coord)
    if not dna_coords:
        return set(), "no_dna_atoms"
    dna_coords = np.asarray(dna_coords, dtype=np.float32)

    # Build protein residue lists and atom coord map.
    prot_res_global = []
    chain_to_indices = {}
    for ch in model.get_chains():
        prot_res = [res for res in ch if _is_aa_res(res)]
        if not prot_res:
            continue
        idxs = []
        for res in prot_res:
            idxs.append(len(prot_res_global))
            prot_res_global.append(res)
        chain_to_indices[ch.id] = idxs

    if not prot_res_global:
        return set(), "no_protein_residues"

    prot_coords = []
    prot_res_idx = []
    for ridx, res in enumerate(prot_res_global):
        for atom in res.get_atoms():
            if _is_h(atom):
                continue
            prot_coords.append(atom.coord)
            prot_res_idx.append(ridx)
    if not prot_coords:
        return set(), "no_protein_atoms"
    prot_coords = np.asarray(prot_coords, dtype=np.float32)
    prot_res_idx = np.asarray(prot_res_idx, dtype=np.int64)

    # Compute min distance from each protein atom to DNA atoms.
    if _cKDTree is not None:
        tree = _cKDTree(dna_coords)
        dists, _ = tree.query(prot_coords, k=1)
        dists = dists.astype(np.float32)
    elif _cdist is not None:
        dists = np.zeros((prot_coords.shape[0],), dtype=np.float32)
        chunk = 5000
        for i in range(0, prot_coords.shape[0], chunk):
            dd = _cdist(prot_coords[i : i + chunk], dna_coords)
            dists[i : i + chunk] = dd.min(axis=1).astype(np.float32)
    else:
        dna_atoms = []
        for ch in model.get_chains():
            _, atoms = _collect_residue_atoms(ch, _is_dna_res)
            dna_atoms.extend(atoms)
        ns = NeighborSearch(dna_atoms)
        dists = np.full((prot_coords.shape[0],), np.inf, dtype=np.float32)
        for i, coord in enumerate(prot_coords):
            hits = ns.search(coord, float(radius + buffer_radius), level="A")
            if hits:
                dists[i] = min(float(np.linalg.norm(coord - h.coord)) for h in hits)

    # Aggregate min distances per residue.
    min_dist = np.full((len(prot_res_global),), np.inf, dtype=np.float32)
    np.minimum.at(min_dist, prot_res_idx, dists)

    selected_keys = set()
    for ch_id, idxs in chain_to_indices.items():
        if not idxs:
            continue
        core_mask = [min_dist[i] <= float(radius) for i in idxs]
        buf_mask = [min_dist[i] <= float(radius + buffer_radius) for i in idxs]
        n = len(idxs)
        i = 0
        keep_idx = set()
        while i < n:
            if not buf_mask[i]:
                i += 1
                continue
            j = i
            has_core = False
            while j < n and buf_mask[j]:
                if core_mask[j]:
                    has_core = True
                j += 1
            seg_len = j - i
            if has_core and seg_len >= int(min_fragment_len):
                seg_start = max(0, i - int(fragment_pad))
                seg_end = min(n, j + int(fragment_pad))
                for k in range(seg_start, seg_end):
                    keep_idx.add(k)
            i = j
        for k in sorted(keep_idx):
            res = prot_res_global[idxs[k]]
            selected_keys.add((res.get_parent().id, int(res.id[1])))

    if len(selected_keys) < int(min_total_res):
        return set(), "local_too_small"
    return selected_keys, None


def _has_contact_between_atoms(prot_atoms, dna_atoms, cutoff: float) -> bool:
    if not prot_atoms or not dna_atoms:
        return False
    ns = NeighborSearch(prot_atoms)
    for atom in dna_atoms:
        try:
            if ns.search(atom.coord, float(cutoff), level="A"):
                return True
        except Exception:
            continue
    return False


def _residue_center(res):
    coords = [a.coord for a in res.get_atoms() if a.element != "H"]
    if not coords:
        coords = [a.coord for a in res.get_atoms()]
    arr = np.asarray(coords, dtype=np.float32)
    return arr.mean(axis=0) if len(arr) else np.zeros(3, dtype=np.float32)


def _distance(a, b):
    return float(np.linalg.norm(a - b))


def _write_errors_csv(errors: List[Dict], out_path: Path) -> None:
    if errors:
        df = pd.DataFrame(errors)
    else:
        df = pd.DataFrame(columns=["pdb_id", "stage", "chain", "error"])
    df.to_csv(out_path, index=False, encoding="utf-8")


def _build_processing_report(
    stats: Dict,
    sample_count: int,
    contact_row_count: int,
    adsorption_region_total: int,
    enable_blind_hotspot: bool,
    lock_feature_dim: int,
    esm_feature_dim: int,
    edge_feature_dim: int,
    esm2_active: bool,
    esm2_dim: int,
    esm2_target_dim: int,
    esm2_source: str,
    esm_backend: str,
    esm_missing_policy: str,
    strict_mode: bool,
    strict_physics: bool,
    use_physics_tools: bool,
    apbs_exe: str,
    esm_fusion_mode: str,
    sample_strategy: str,
) -> Dict:
    return {
        **stats,
        "sample_count": int(sample_count),
        "contact_row_count": int(contact_row_count),
        "parse_success_rate": round(stats["parse_ok_files"] / max(1, stats["total_files"]), 4),
        "pair_contact_success_rate": round(stats["valid_pairs_with_contacts"] / max(1, stats["total_pairs_examined"]), 4),
        "adsorption_region_total": int(adsorption_region_total),
        "adsorption_surface_precomputed": bool(enable_blind_hotspot),
        "blind_hotspot_max_overlap": 0.0,
        "lock_feature_dim": int(lock_feature_dim),
        "esm_feature_dim": int(esm_feature_dim),
        "edge_feature_dim": int(edge_feature_dim),
        "use_esm2": True,
        "esm2_active": bool(esm2_active),
        "esm2_dim": int(esm2_dim),
        "esm2_target_dim": int(esm2_target_dim),
        "esm2_source": esm2_source,
        "esm_backend": esm_backend,
        "esm_missing_policy": str(esm_missing_policy),
        "strict_mode": bool(strict_mode),
        "strict_physics": bool(strict_physics),
        "use_physics_tools": bool(use_physics_tools),
        "apbs_exe": apbs_exe,
        "esm_fusion_mode": esm_fusion_mode,
        "sample_strategy": str(sample_strategy),
    }


def _extract_dna_seq(chain):
    seq = []
    for res in chain:
        if _is_dna_res(res):
            rn = res.get_resname().strip().upper()
            if rn.startswith("D") and len(rn) > 1:
                seq.append(rn[1])
            else:
                seq.append(rn[0] if rn else "N")
    return "".join([c if c in {"A", "C", "G", "T", "U"} else "N" for c in seq])


def _dna_base_onehot(dna_residues: list) -> np.ndarray:
    onehots = []
    for res in dna_residues:
        rn = res.get_resname().strip().upper()
        if rn.startswith("D") and len(rn) > 1:
            base = rn[1]
        else:
            base = rn[0] if rn else "N"
        base = base if base in DNA_STRICT else "N"
        oh = np.zeros((len(DNA_BASES),), dtype=np.float32)
        oh[DNA_BASE_INDEX[base]] = 1.0
        onehots.append(oh)
    if not onehots:
        return np.zeros((0, len(DNA_BASES)), dtype=np.float32)
    return np.asarray(onehots, dtype=np.float32)


def _is_strict_dna_chain(chain):
    """
    Enforce DNA-only alphabet ATCG.
    Return (is_valid, seq, bad_tokens).
    """
    seq = _extract_dna_seq(chain)
    bad = sorted({c for c in seq if c not in DNA_STRICT})
    return (len(seq) > 0 and len(bad) == 0), seq, bad


def _dna_backbone_trace(dna_residues):
    pts = []
    for res in dna_residues:
        atom = None
        if "P" in res:
            atom = res["P"]
        elif "C4'" in res:
            atom = res["C4'"]
        elif "C3'" in res:
            atom = res["C3'"]
        if atom is not None:
            pts.append(np.asarray(atom.coord, dtype=np.float32))
        else:
            pts.append(_residue_center(res))
    if not pts:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(pts, dtype=np.float32)


def _dna_atom_type(atom_name: str) -> str:
    name = atom_name.strip()
    if name in DNA_BACKBONE_ATOMS:
        return "backbone"
    return "base"


def _dna_base_orientation(dna_residues):
    """
    Compute base-centric geometry for each nucleotide:
    - base centroid
    - base plane normal (via PCA)
    - glycosidic vector (C1' -> N9/N1 or centroid fallback)
    Returns (centroids, normals, glyco_vecs, valid_mask).
    """
    centroids = []
    normals = []
    glyco_vecs = []
    valid = []
    for res in dna_residues:
        base_atoms = []
        for atom in res.get_atoms():
            if atom.element == "H":
                continue
            if _dna_atom_type(atom.get_name()) == "base":
                base_atoms.append(atom)
        if base_atoms:
            coords = np.asarray([a.coord for a in base_atoms], dtype=np.float32)
            centroid = coords.mean(axis=0)
            x = coords - centroid[None, :]
            cov = x.T @ x
            try:
                vals, vecs = np.linalg.eigh(cov)
                normal = vecs[:, 0]
                nrm = float(np.linalg.norm(normal))
                if nrm > 1e-6:
                    normal = normal / nrm
                else:
                    normal = np.zeros(3, dtype=np.float32)
            except Exception:
                normal = np.zeros(3, dtype=np.float32)
        else:
            centroid = _residue_center(res)
            normal = np.zeros(3, dtype=np.float32)

        c1 = res["C1'"] if "C1'" in res else (res["C1*"] if "C1*" in res else None)
        n9 = res["N9"] if "N9" in res else None
        n1 = res["N1"] if "N1" in res else None
        anchor = n9 if n9 is not None else (n1 if n1 is not None else None)
        if c1 is not None and anchor is not None:
            vec = np.asarray(anchor.coord, dtype=np.float32) - np.asarray(c1.coord, dtype=np.float32)
        elif c1 is not None:
            vec = np.asarray(centroid, dtype=np.float32) - np.asarray(c1.coord, dtype=np.float32)
        else:
            vec = np.zeros(3, dtype=np.float32)
        vnorm = float(np.linalg.norm(vec))
        if vnorm > 1e-6:
            vec = vec / vnorm
            v_ok = 1.0
        else:
            vec = np.zeros(3, dtype=np.float32)
            v_ok = 0.0

        c_ok = 1.0 if base_atoms else 0.0
        centroids.append(np.asarray(centroid, dtype=np.float32))
        normals.append(np.asarray(normal, dtype=np.float32))
        glyco_vecs.append(np.asarray(vec, dtype=np.float32))
        valid.append(1.0 if (c_ok > 0.5 and v_ok > 0.5) else 0.0)

    if not centroids:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    return (
        np.asarray(centroids, dtype=np.float32),
        np.asarray(normals, dtype=np.float32),
        np.asarray(glyco_vecs, dtype=np.float32),
        np.asarray(valid, dtype=np.float32),
    )


def _rbf(dists, n_bins=32, low=0.0, high=20.0):
    mu = np.linspace(low, high, n_bins, dtype=np.float32)
    sigma = (high - low) / n_bins
    x = dists[:, None]
    return np.exp(-((x - mu) / sigma) ** 2).astype(np.float32)


def _center_positions(pos, dna_trace):
    """
    Remove global translation only (biologically irrelevant lab-frame shift).
    Keep relative geometry and scale unchanged.
    """
    if pos.size == 0:
        return pos, dna_trace
    center = pos.mean(axis=0, keepdims=True).astype(np.float32)
    pos_c = pos - center
    if dna_trace.size == 0:
        return pos_c, dna_trace
    dna_c = dna_trace - center
    return pos_c.astype(np.float32), dna_c.astype(np.float32)


def _clip01(x: float) -> float:
    return float(np.clip(float(x), 0.0, 1.0))


def _pca_flatness_score(coords: np.ndarray) -> float:
    """
    Scale-invariant flatness proxy from PCA eigenvalue ratios.
    1.0 means highly planar; 0.0 means isotropic/ill-defined.
    """
    if coords is None or coords.ndim != 2 or coords.shape[0] < 4:
        return 0.0
    x = np.asarray(coords, dtype=np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    cov = np.cov(x.T)
    try:
        ev = np.linalg.eigvalsh(cov)
    except Exception:
        return 0.0
    ev = np.sort(np.maximum(ev, 0.0))[::-1]  # l1 >= l2 >= l3 >= 0
    if ev.shape[0] < 3:
        return 0.0
    denom = float(ev.sum()) + 1e-8
    return _clip01(1.0 - float(ev[2]) / denom)


def _local_geom_features(pos: np.ndarray, idx: int, radius: float = 8.0) -> np.ndarray:
    """
    Local geometry proxy from neighborhood PCA.
    Returns [planarity, linearity, curvature, density].
    """
    if pos is None or pos.ndim != 2 or pos.shape[0] == 0:
        return np.zeros((4,), dtype=np.float32)
    center = pos[idx]
    deltas = pos - center[None, :]
    d = np.sqrt((deltas * deltas).sum(axis=1))
    mask = (d > 1e-6) & (d <= float(radius))
    neigh = pos[mask]
    neigh_count = int(neigh.shape[0])
    if neigh_count < 3:
        return np.zeros((4,), dtype=np.float32)
    x = neigh - neigh.mean(axis=0, keepdims=True)
    cov = (x.T @ x) / max(1, neigh_count)
    try:
        ev = np.linalg.eigvalsh(cov)
    except Exception:
        return np.zeros((4,), dtype=np.float32)
    ev = np.sort(np.maximum(ev, 0.0))[::-1]  # l1 >= l2 >= l3
    if ev.shape[0] < 3:
        return np.zeros((4,), dtype=np.float32)
    denom = float(np.sum(ev)) + 1e-8
    planarity = _clip01(1.0 - float(ev[2]) / denom)
    linearity = _clip01((float(ev[0]) - float(ev[1])) / (float(ev[0]) + 1e-8))
    curvature = _clip01(float(ev[2]) / denom)
    density = _clip01(float(neigh_count) / 20.0)
    return np.asarray([planarity, linearity, curvature, density], dtype=np.float32)


def _adsorption_seed_score(res_key, res, physics_by_res: Optional[Dict]) -> float:
    """
    Adsorption-prone proxy for surface residues:
    emphasize positive charge, hydrophobic/aromatic propensity, SASA, and flexibility.
    """
    rn = res.get_resname().strip().upper()
    aromatic = 1.0 if rn in AROMATIC_SET else 0.0
    atoms = list(res.get_atoms())
    bfac = np.mean([float(a.get_bfactor()) for a in atoms]) if atoms else 0.0
    bfac_n = _clip01(float(bfac) / 80.0)
    if physics_by_res is not None and res_key in physics_by_res:
        pv = physics_by_res.get(res_key, {})
        charge_pos = _clip01((float(pv.get("electric_n", 0.0)) + 1.0) / 2.0)
        hydro_n = _clip01(float(pv.get("hydro_n", 0.0)))
        sasa_n = _clip01(float(pv.get("sasa_n", 0.0)))
        pocket_n = _clip01(float(pv.get("pocket_frac", 0.0)))
        return float(
            0.35 * charge_pos + 0.20 * hydro_n + 0.15 * aromatic + 0.15 * sasa_n + 0.10 * bfac_n + 0.05 * pocket_n
        )

    charge = float(CHARGE.get(rn, 0.0))
    charge_pos = _clip01((charge + 1.0) / 2.0)
    hydro_n = _clip01((HYDRO.get(rn, 0.0) + 4.5) / 9.0)
    sasa = float(getattr(res, "sasa", 0.0))
    sasa_n = _clip01(sasa / 250.0)
    return float(0.40 * charge_pos + 0.25 * hydro_n + 0.15 * aromatic + 0.10 * sasa_n + 0.10 * bfac_n)


def _build_adsorption_regions(
    protein_chains,
    physics_by_res: Optional[Dict],
    seed_radius: float = 10.0,
    patch_expand: float = 8.0,
) -> List[Dict]:
    """
    Precompute adsorption-prone surface regions once per PDB.
    Returns list of regions sorted by seed score desc.
    """
    prot_res = []
    for ch in protein_chains:
        rr, _ = _collect_residue_atoms(ch, _is_aa_res)
        prot_res.extend(rr)
    if not prot_res:
        return []

    lookup = {(r.get_parent().id, int(r.id[1])): r for r in prot_res}
    all_residue_centers = {k: _residue_center(r) for k, r in lookup.items()}
    surface_keys = {k for k, r in lookup.items() if float(getattr(r, "sasa", 0.0)) > 5.0}
    if not surface_keys:
        return []

    scored = []
    for k in surface_keys:
        res = lookup.get(k)
        if res is None:
            continue
        score = _adsorption_seed_score(k, res, physics_by_res=physics_by_res)
        if score <= 0.0:
            continue
        scored.append((k, float(score)))
    scored.sort(key=lambda x: x[1], reverse=True)

    seeds = []
    seed_centers = np.zeros((0, 3), dtype=np.float32)
    for k, score in scored:
        center = all_residue_centers.get(k)
        if center is None:
            continue
        center_arr = np.asarray(center, dtype=np.float32)
        if seed_centers.shape[0] > 0:
            if _cKDTree is not None:
                if _cKDTree(seed_centers).query_ball_point(center_arr, r=float(seed_radius)):
                    continue
            else:
                d = np.sqrt(((seed_centers - center_arr[None, :]) ** 2).sum(axis=1))
                if np.any(d <= float(seed_radius)):
                    continue
        seeds.append((k, score))
        seed_centers = np.concatenate([seed_centers, center_arr[None, :]], axis=0)

    regions: List[Dict] = []
    for seed_key, seed_score in seeds:
        seed_center = all_residue_centers.get(seed_key)
        if seed_center is None:
            continue
        region_keys = set()
        for k in surface_keys:
            cc = all_residue_centers.get(k)
            if cc is None:
                continue
            if _distance(seed_center, cc) <= float(patch_expand):
                region_keys.add(k)
        if not region_keys:
            continue
        regions.append(
            {
                "seed_key": seed_key,
                "seed_score": float(seed_score),
                "region_keys": region_keys,
            }
        )
    return regions


def _compute_local_frames(
    pos: np.ndarray,
    radius: float = 10.0,
    diff_all: Optional[np.ndarray] = None,
    dist_mat: Optional[np.ndarray] = None,
):
    """
    Build a right-handed local frame for each node from neighborhood PCA.
    Returns frames with shape [N, 3, 3] where columns are basis vectors.
    """
    n = int(pos.shape[0])
    if n == 0:
        return np.zeros((0, 3, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    if diff_all is None or dist_mat is None:
        diff_all = pos[:, None, :] - pos[None, :, :]
        dist_mat = np.sqrt((diff_all * diff_all).sum(axis=2))
    frames = np.zeros((n, 3, 3), dtype=np.float32)
    valid = np.ones((n,), dtype=np.float32)
    eye = np.eye(3, dtype=np.float32)
    for i in range(n):
        mask = (dist_mat[i] > 1e-6) & (dist_mat[i] <= radius)
        neigh = diff_all[i][mask]
        if neigh.shape[0] < 2:
            frames[i] = eye
            valid[i] = 0.0
            continue
        cov = neigh.T @ neigh / max(1, neigh.shape[0])
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        vecs = vecs[:, order]
        e1 = vecs[:, 0]
        e2 = vecs[:, 1]
        e3 = np.cross(e1, e2)
        if np.linalg.norm(e3) < 1e-8:
            frames[i] = eye
            valid[i] = 0.0
            continue
        e1 = e1 / (np.linalg.norm(e1) + 1e-8)
        e2 = e2 / (np.linalg.norm(e2) + 1e-8)
        e3 = e3 / (np.linalg.norm(e3) + 1e-8)
        frame = np.stack([e1, e2, e3], axis=1).astype(np.float32)
        if np.linalg.det(frame) < 0:
            frame[:, 2] = -frame[:, 2]
        frames[i] = frame
    return frames, valid


# ---------------------------------------------------------------------------
# Modular Site ↔ DNA Feature Functions
# ---------------------------------------------------------------------------

def _compute_dna_proximity_features(
    site_residues: list,
    dna_residues: list,
    dna_proximity_k: int = 12,
) -> Dict:
    """
    Compute per-nucleotide distances from each DNA nucleotide to the nearest
    site residue heavy atom.  Identify the *proximity zone* — the K closest
    nucleotides — without cutting the DNA chain.

    Parameters
    ----------
    site_residues : list[Bio.PDB.Residue]
        Protein residues that form the binding site.
    dna_residues : list[Bio.PDB.Residue]
        All nucleotides in the DNA chain, in sequence order.
    dna_proximity_k : int
        Number of closest nucleotides to mark as the proximity zone.

    Returns
    -------
    dict with:
        - proximity_dists       : np.ndarray [L_dna] min distance per nt (Å)
        - proximity_zone_indices: np.ndarray [K']    0-based indices (seq order, contiguous window)
        - proximity_zone_seq    : str                K-nt subsequence
        - proximity_zone_dists  : np.ndarray [K']    distances for zone only
        - proximity_mask        : np.ndarray [L_dna] 1.0 for zone, 0.0 otherwise
        - proximity_topk_indices: np.ndarray [K']    0-based indices (top-K closest, non-contiguous)
        - proximity_topk_mask   : np.ndarray [L_dna] 1.0 for top-K, 0.0 otherwise
        - proximity_topk_dists  : np.ndarray [K']    distances for top-K only
        - dna_proximity_k       : int                actual K used (may be < requested)
    """
    if not site_residues or not dna_residues:
        n_dna = len(dna_residues) if dna_residues else 0
        return {
            "proximity_dists": np.full((n_dna,), 999.0, dtype=np.float32),
            "proximity_zone_indices": np.array([], dtype=np.int64),
            "proximity_zone_seq": "",
            "proximity_zone_dists": np.array([], dtype=np.float32),
            "proximity_mask": np.zeros((n_dna,), dtype=np.float32),
            "proximity_topk_indices": np.array([], dtype=np.int64),
            "proximity_topk_mask": np.zeros((n_dna,), dtype=np.float32),
            "proximity_topk_dists": np.array([], dtype=np.float32),
            "dna_proximity_k": 0,
            "proximity_zone_start": -1,
            "proximity_zone_end": -1,
        }

    # Collect all heavy-atom coordinates from site residues for fast distance
    # computation via broadcasting.
    site_coords = []
    for res in site_residues:
        for atom in res.get_atoms():
            if atom.element != "H":
                site_coords.append(atom.coord)
    if not site_coords:
        # Fallback: include all atoms if no heavy atoms found.
        for res in site_residues:
            for atom in res.get_atoms():
                site_coords.append(atom.coord)
    site_coords = np.asarray(site_coords, dtype=np.float32)  # [M, 3]

    # Batch all nucleotide atoms, compute distances once, then scatter-min
    # back to per-nucleotide slots.
    n_dna = len(dna_residues)
    nt_min_dists = np.full((n_dna,), 999.0, dtype=np.float32)
    all_nt_coords = []
    all_nt_owner = []  # which nucleotide index each atom belongs to
    for i, nt_res in enumerate(dna_residues):
        coords_i = [a.coord for a in nt_res.get_atoms() if a.element != "H"]
        if not coords_i:
            coords_i = [a.coord for a in nt_res.get_atoms()]
        for c in coords_i:
            all_nt_coords.append(c)
            all_nt_owner.append(i)
    if all_nt_coords:
        all_nt_coords = np.asarray(all_nt_coords, dtype=np.float32)  # [total_atoms, 3]
        all_nt_owner = np.asarray(all_nt_owner, dtype=np.int64)      # [total_atoms]
        
        # Use cKDTree to find distance from each DNA atom to nearest site atom
        from scipy.spatial import cKDTree
        tree = cKDTree(site_coords)
        atom_min_dists, _ = tree.query(all_nt_coords, k=1)
        
        # Scatter minimum back to per-nucleotide using np.minimum.at
        np.minimum.at(nt_min_dists, all_nt_owner, atom_min_dists)

    # Identify K-length *contiguous* proximity window with minimal mean distance.
    actual_k = min(int(dna_proximity_k), n_dna)
    if actual_k <= 0:
        return {
            "proximity_dists": nt_min_dists,
            "proximity_zone_indices": np.array([], dtype=np.int64),
            "proximity_zone_seq": "",
            "proximity_zone_dists": np.array([], dtype=np.float32),
            "proximity_mask": np.zeros((n_dna,), dtype=np.float32),
            "proximity_topk_indices": np.array([], dtype=np.int64),
            "proximity_topk_mask": np.zeros((n_dna,), dtype=np.float32),
            "proximity_topk_dists": np.array([], dtype=np.float32),
            "dna_proximity_k": 0,
            "proximity_zone_start": -1,
            "proximity_zone_end": -1,
        }

    if actual_k >= n_dna:
        zone_start = 0
        zone_indices = np.arange(n_dna, dtype=np.int64)
    else:
        cumsum = np.concatenate([[0.0], np.cumsum(nt_min_dists, dtype=np.float32)])
        window_sums = cumsum[actual_k:] - cumsum[:-actual_k]
        zone_start = int(np.argmin(window_sums))
        zone_indices = np.arange(zone_start, zone_start + actual_k, dtype=np.int64)

    # Build proximity zone sequence.
    zone_seq_chars = []
    for idx in zone_indices:
        rn = dna_residues[idx].get_resname().strip().upper()
        if rn.startswith("D") and len(rn) > 1:
            zone_seq_chars.append(rn[1])
        else:
            zone_seq_chars.append(rn[0] if rn else "N")
    zone_seq = "".join(c if c in {"A", "C", "G", "T"} else "N" for c in zone_seq_chars)

    # Proximity mask.
    mask = np.zeros((n_dna,), dtype=np.float32)
    mask[zone_indices] = 1.0

    # Non-contiguous top-K mask (closest nucleotides).
    topk_indices = np.argsort(nt_min_dists)[:actual_k] if actual_k > 0 else np.array([], dtype=np.int64)
    topk_mask = np.zeros((n_dna,), dtype=np.float32)
    if topk_indices.size > 0:
        topk_mask[topk_indices] = 1.0

    return {
        "proximity_dists": nt_min_dists,
        "proximity_zone_indices": zone_indices.astype(np.int64),
        "proximity_zone_seq": zone_seq,
        "proximity_zone_dists": nt_min_dists[zone_indices],
        "proximity_mask": mask,
        "proximity_topk_indices": topk_indices.astype(np.int64),
        "proximity_topk_mask": topk_mask,
        "proximity_topk_dists": nt_min_dists[topk_indices] if topk_indices.size > 0 else np.array([], dtype=np.float32),
        "dna_proximity_k": int(actual_k),
        "proximity_zone_start": int(zone_start),
        "proximity_zone_end": int(zone_start + actual_k - 1) if actual_k > 0 else -1,
    }


def _compute_site_shape_descriptors(
    site_residues: list,
) -> Dict:
    """
    Site-level shape descriptors from PCA eigenvalue analysis and SASA.

    Biologically, binding-site geometry (concavity, flatness, compactness)
    strongly influences aptamer selection: concave sites tend to favour
    structured aptamers, flat patches favour linear/flexible motifs.

    Returns
    -------
    dict with:
        - site_curvature_proxy  : float  λ₃/(λ₁+λ₂+λ₃)  (0=flat, higher=curved)
        - site_surface_area_proxy: float  mean SASA per site residue (Å²)
        - site_compactness      : float  gyration-based compactness [0,1]
    """
    if not site_residues:
        return {
            "site_curvature_proxy": 0.0,
            "site_surface_area_proxy": 0.0,
            "site_compactness": 0.0,
        }

    centers = np.asarray(
        [_residue_center(r) for r in site_residues], dtype=np.float32
    )

    # --- PCA curvature ---
    curvature = 0.0
    if centers.shape[0] >= 4:
        x = centers - centers.mean(axis=0, keepdims=True)
        cov = np.cov(x.T)
        try:
            ev = np.linalg.eigvalsh(cov)
        except Exception:
            ev = np.zeros(3)
        ev = np.sort(np.maximum(ev, 0.0))[::-1]  # λ₁ ≥ λ₂ ≥ λ₃
        denom = float(ev.sum()) + 1e-8
        curvature = float(ev[2]) / denom if ev.shape[0] >= 3 else 0.0

    # --- Mean SASA ---
    sasa_vals = [float(getattr(r, "sasa", 0.0)) for r in site_residues]
    mean_sasa = float(np.mean(sasa_vals)) if sasa_vals else 0.0

    # --- Compactness: ratio of radius of gyration to max pairwise distance ---
    compactness = 0.0
    if centers.shape[0] >= 2:
        centroid = centers.mean(axis=0)
        rg = float(np.sqrt(((centers - centroid) ** 2).sum(axis=1).mean()))
        # Max pairwise distance (diameter estimate).
        if _pdist is not None:
            max_dist = float(_pdist(centers).max())
        else:
            max_dist = float(np.linalg.norm(centers - centroid, axis=1).max() * 2.0)
        # Compactness: 1 when all residues at centroid, lower for spread-out sites.
        compactness = _clip01(1.0 - rg / (max_dist + 1e-8)) if max_dist > 1e-6 else 1.0

    return {
        "site_curvature_proxy": round(float(curvature), 6),
        "site_surface_area_proxy": round(float(mean_sasa), 4),
        "site_compactness": round(float(compactness), 6),
    }


def _compute_mating_geometry(
    site_residues: list,
    dna_residues: list,
    proximity_zone_indices: np.ndarray,
) -> Dict:
    """
    Geometry descriptors for the interface between a protein site and its
    DNA proximity zone.  These capture the spatial relationship that the
    SE(3)-equivariant GNN needs to reason about binding compatibility.

    Returns
    -------
    dict with:
        - site_centroid          : list[float]  [x,y,z]
        - dna_zone_centroid      : list[float]  [x,y,z]
        - site_to_dna_min_dist   : float        Å
        - site_to_dna_mean_dist  : float        Å
        - site_to_dna_direction  : list[float]  unit vector DNA->site [x,y,z]
    """
    empty = {
        "site_centroid": [0.0, 0.0, 0.0],
        "dna_zone_centroid": [0.0, 0.0, 0.0],
        "site_to_dna_min_dist": 999.0,
        "site_to_dna_mean_dist": 999.0,
        "site_to_dna_direction": [0.0, 0.0, 0.0],
    }
    if not site_residues or not dna_residues:
        return empty

    site_centers = np.asarray(
        [_residue_center(r) for r in site_residues], dtype=np.float32
    )
    site_centroid = site_centers.mean(axis=0)

    # DNA proximity zone centroids.
    if proximity_zone_indices is not None and len(proximity_zone_indices) > 0:
        zone_centers = np.asarray(
            [_residue_center(dna_residues[i]) for i in proximity_zone_indices],
            dtype=np.float32,
        )
    else:
        # Fallback: use all DNA nucleotides.
        zone_centers = np.asarray(
            [_residue_center(r) for r in dna_residues], dtype=np.float32
        )
    if zone_centers.size == 0:
        return empty
    dna_zone_centroid = zone_centers.mean(axis=0)

    # Min / mean distance: site residue centers -> DNA nucleotide centers.
    # Using centers rather than all-atom for efficiency; the proximity features
    # already captured fine-grained atom-level distances.
    diffs = site_centers[:, None, :] - zone_centers[None, :, :]  # [S, D, 3]
    pairwise = np.sqrt((diffs * diffs).sum(axis=2))  # [S, D]
    min_dist = float(pairwise.min())
    mean_dist = float(pairwise.min(axis=0).mean())  # Mean of per-nt min distances.

    # Direction vector: DNA zone centroid → site centroid.
    direction = site_centroid - dna_zone_centroid
    norm = float(np.linalg.norm(direction))
    if norm > 1e-6:
        direction = direction / norm
    else:
        direction = np.zeros(3, dtype=np.float32)

    return {
        "site_centroid": [round(float(x), 4) for x in site_centroid],
        "dna_zone_centroid": [round(float(x), 4) for x in dna_zone_centroid],
        "site_to_dna_min_dist": round(min_dist, 4),
        "site_to_dna_mean_dist": round(mean_dist, 4),
        "site_to_dna_direction": [round(float(x), 6) for x in direction],
    }


def _build_pair_edges(pos: np.ndarray, cutoff: float = 10.0, rbf_bins: int = 32, rbf_high: Optional[float] = None):
    """
    Build pairwise structural edge features:
    [RBF(dist, rbf_bins), unit_vec_in_i_frame(3), relative_rotation_i_to_j(9), normalized_dist(1)].
    By default RBF upper bound tracks cutoff to avoid dead high-distance bins.

    Uses vectorized distance pre-filtering to avoid O(N²) Python-level checks.
    """
    if rbf_high is None or float(rbf_high) <= 0.0:
        rbf_high = float(cutoff)
    rbf_bins = int(max(1, rbf_bins))
    n = int(pos.shape[0])
    frames, frame_valid = _compute_local_frames(pos, radius=cutoff)

    if n == 0:
        return (
            np.zeros((2, 0), dtype=np.int64),
            np.zeros((0, int(rbf_bins + 13)), dtype=np.float32),
            frames,
            frame_valid,
        )

    # Vectorized pairwise distance matrix — filter edges before Python loop.
    diff_all = pos[:, None, :] - pos[None, :, :]  # [N, N, 3]
    dist_mat = np.sqrt((diff_all * diff_all).sum(axis=2))  # [N, N]
    # Upper-triangle mask for undirected pairs within cutoff.
    ii, jj = np.where(np.triu(dist_mat <= cutoff, k=1))

    if len(ii) == 0:
        return (
            np.zeros((2, 0), dtype=np.int64),
            np.zeros((0, int(rbf_bins + 13)), dtype=np.float32),
            frames,
            frame_valid,
        )

    cutoff_inv = 1.0 / max(float(cutoff), 1e-6)
    edges = []
    feats = []
    for idx in range(len(ii)):
        i = int(ii[idx])
        j = int(jj[idx])
        vec = diff_all[i, j]  # pos[j] - pos[i], already computed
        dist = float(dist_mat[i, j])
        dist_arr = np.asarray([dist], dtype=np.float32)
        rbf = _rbf(dist_arr, n_bins=rbf_bins, low=0.0, high=float(rbf_high))[0]
        unit = vec / max(dist, 1e-8)

        fi = frames[i]
        fj = frames[j]
        unit_i = fi.T @ unit
        rot_ij = (fi.T @ fj).reshape(-1)
        norm_dist = np.asarray([dist * cutoff_inv], dtype=np.float32)
        feat_ij = np.concatenate(
            [rbf, unit_i.astype(np.float32), rot_ij.astype(np.float32), norm_dist]
        )

        unit_j = fj.T @ (-unit)
        rot_ji = (fj.T @ fi).reshape(-1)
        feat_ji = np.concatenate(
            [rbf, unit_j.astype(np.float32), rot_ji.astype(np.float32), norm_dist]
        )

        edges.append([i, j])
        feats.append(feat_ij)
        edges.append([j, i])
        feats.append(feat_ji)

    edge_index = np.asarray(edges, dtype=np.int64).T
    edge_attr = np.asarray(feats, dtype=np.float32)
    return edge_index, edge_attr, frames, frame_valid


def _compute_local_frames_fast(
    pos: np.ndarray,
    radius: float = 10.0,
    diff_all: Optional[np.ndarray] = None,
    dist_mat: Optional[np.ndarray] = None,
):
    n = int(pos.shape[0])
    if n == 0:
        return np.zeros((0, 3, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    if diff_all is None or dist_mat is None:
        diff_all = pos[:, None, :] - pos[None, :, :]
        dist_mat = np.sqrt((diff_all * diff_all).sum(axis=2))
    frames = np.zeros((n, 3, 3), dtype=np.float32)
    valid = np.ones((n,), dtype=np.float32)
    eye = np.eye(3, dtype=np.float32)
    for i in range(n):
        mask = (dist_mat[i] > 1e-6) & (dist_mat[i] <= radius)
        neigh = diff_all[i][mask]
        if neigh.shape[0] < 2:
            frames[i] = eye
            valid[i] = 0.0
            continue
        cov = neigh.T @ neigh / max(1, neigh.shape[0])
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        vecs = vecs[:, order]
        e1 = vecs[:, 0]
        e2 = vecs[:, 1]
        e3 = np.cross(e1, e2)
        if np.linalg.norm(e3) < 1e-8:
            frames[i] = eye
            valid[i] = 0.0
            continue
        e1 = e1 / (np.linalg.norm(e1) + 1e-8)
        e2 = e2 / (np.linalg.norm(e2) + 1e-8)
        e3 = e3 / (np.linalg.norm(e3) + 1e-8)
        frame = np.stack([e1, e2, e3], axis=1).astype(np.float32)
        if np.linalg.det(frame) < 0:
            frame[:, 2] = -frame[:, 2]
        frames[i] = frame
    return frames, valid


def _build_pair_edges_fast(pos: np.ndarray, cutoff: float = 10.0, rbf_bins: int = 32, rbf_high: Optional[float] = None):
    if rbf_high is None or float(rbf_high) <= 0.0:
        rbf_high = float(cutoff)
    rbf_bins = int(max(1, rbf_bins))
    n = int(pos.shape[0])
    if n == 0:
        return (
            np.zeros((2, 0), dtype=np.int64),
            np.zeros((0, int(rbf_bins + 13)), dtype=np.float32),
            np.zeros((0, 3, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    diff_all = pos[:, None, :] - pos[None, :, :]
    dist_mat = np.sqrt((diff_all * diff_all).sum(axis=2))
    frames, frame_valid = _compute_local_frames_fast(pos, radius=cutoff, diff_all=diff_all, dist_mat=dist_mat)
    ii, jj = np.where(np.triu(dist_mat <= cutoff, k=1))
    if len(ii) == 0:
        return (
            np.zeros((2, 0), dtype=np.int64),
            np.zeros((0, int(rbf_bins + 13)), dtype=np.float32),
            frames,
            frame_valid,
        )
    cutoff_inv = 1.0 / max(float(cutoff), 1e-6)
    vecs = diff_all[ii, jj]
    dists = dist_mat[ii, jj].astype(np.float32)
    rbfs = _rbf(dists, n_bins=rbf_bins, low=0.0, high=float(rbf_high)).astype(np.float32)
    units = vecs / np.maximum(dists[:, None], 1e-8)
    fi = frames[ii]
    fj = frames[jj]
    unit_i = np.einsum("eji,ej->ei", fi, units).astype(np.float32)
    unit_j = np.einsum("eji,ej->ei", fj, -units).astype(np.float32)
    rot_ij = np.einsum("eji,ejk->eik", fi, fj).reshape(len(ii), -1).astype(np.float32)
    rot_ji = np.einsum("eji,ejk->eik", fj, fi).reshape(len(ii), -1).astype(np.float32)
    norm_dist = (dists * cutoff_inv)[:, None].astype(np.float32)
    feat_ij = np.concatenate([rbfs, unit_i, rot_ij, norm_dist], axis=1)
    feat_ji = np.concatenate([rbfs, unit_j, rot_ji, norm_dist], axis=1)
    edge_index = np.stack([np.concatenate([ii, jj]), np.concatenate([jj, ii])], axis=0).astype(np.int64)
    edge_attr = np.concatenate([feat_ij, feat_ji], axis=0).astype(np.float32)
    return edge_index, edge_attr, frames, frame_valid


_compute_local_frames = _compute_local_frames_fast
_build_pair_edges = _build_pair_edges_fast


class _ESM2Encoder:
    def __init__(self, model_name: str = "facebook/esm2_t30_150M_UR50D", device: str = "cpu"):
        try:
            from transformers import AutoModel, AutoTokenizer
        except Exception as e:
            raise RuntimeError("transformers is required for ESM2 backend") from e
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.device = torch.device(device)
        self.model.to(self.device)
        self.hidden_dim = int(self.model.config.hidden_size)

    def encode_sequence(self, seq: str) -> np.ndarray:
        if not seq:
            return np.zeros((0, self.hidden_dim), dtype=np.float32)
        inputs = self.tokenizer(seq, return_tensors="pt", add_special_tokens=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model(**inputs).last_hidden_state.squeeze(0)  # [L+2, H] for BOS/EOS
        # strip BOS/EOS
        if out.size(0) >= 2:
            out = out[1:-1]
        return out.detach().cpu().numpy().astype(np.float32)


class _FairESMEncoder:
    def __init__(self, model_name: str = "esm2_t30_150M_UR50D", device: str = "cpu"):
        try:
            import esm
        except Exception as e:
            raise RuntimeError("fair-esm is required for --esm_backend fair_esm") from e
        self.esm = esm
        self.model_name = model_name.split("/")[-1] if "/" in model_name else model_name
        self.device = torch.device(device)
        self.model, self.alphabet = self.esm.pretrained.load_model_and_alphabet(self.model_name)
        self.model = self.model.to(self.device)
        self.model.eval()
        self.batch_converter = self.alphabet.get_batch_converter()
        m = re.search(r"t(\d+)_", self.model_name)
        self.repr_layer = int(m.group(1)) if m else 30
        # Infer hidden dim from model for robust handling across variants.
        self.hidden_dim = int(getattr(self.model, "embed_dim", 0) or self.model.layers[0].self_attn.k_proj.in_features)

    def encode_sequence(self, seq: str) -> np.ndarray:
        if not seq:
            return np.zeros((0, self.hidden_dim), dtype=np.float32)
        data = [("protein", seq)]
        _, _, batch_tokens = self.batch_converter(data)
        batch_tokens = batch_tokens.to(self.device)
        with torch.no_grad():
            out = self.model(batch_tokens, repr_layers=[self.repr_layer], return_contacts=False)
            rep = out["representations"][self.repr_layer][0, 1:-1, :]
        return rep.detach().cpu().numpy().astype(np.float32)


def _is_cuda_oom_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cuda out of memory" in msg
        or "cublas_status_alloc_failed" in msg
        or "cuda error" in msg
    )


def _esm_fallback_to_cpu(encoder) -> Optional[str]:
    try:
        encoder.device = torch.device("cpu")
        encoder.model = encoder.model.to(encoder.device)
        encoder.model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None
    except Exception as e:
        return str(e)


def _build_esm2_by_residue(protein_chains, encoder: _ESM2Encoder):
    """
    Build per-residue ESM2 embedding with alignment control.
    Uses X for non-canonical protein-like residues so indices stay aligned.
    """
    by_res = {}
    for ch in protein_chains:
        res_list = [r for r in ch if _is_protein_like_res(r)]
        if not res_list:
            continue
        seq_chars = []
        for r in res_list:
            rn = r.get_resname().strip().upper()
            seq_chars.append(AA3_TO_1.get(rn, "X"))
        seq = "".join(seq_chars)
        if not seq:
            continue
        emb = encoder.encode_sequence(seq)
        n = min(len(res_list), emb.shape[0])
        for i in range(n):
            key = (res_list[i].get_parent().id, int(res_list[i].id[1]))
            by_res[key] = emb[i]
    return by_res, encoder.hidden_dim


def _build_esm2_by_residue_from_precomputed(protein_chains, embedding: torch.Tensor):
    """
    Map precomputed per-residue embedding [L, H] to (chain_id, resseq).
    Traversal follows chain order then residue order, matching old pipeline behavior.
    """
    if embedding is None or embedding.ndim != 2:
        return {}, 0
    emb = embedding.detach().cpu().numpy().astype(np.float32)
    hidden_dim = int(emb.shape[1])
    by_res = {}
    # Prefer mapping to protein-like residues if lengths match.
    res_list_all = []
    for chain in protein_chains:
        res_list_all.extend([res for res in chain if _is_protein_like_res(res)])
    if res_list_all and emb.shape[0] == len(res_list_all):
        seq_idx = 0
        for res in res_list_all:
            key = (res.get_parent().id, int(res.id[1]))
            by_res[key] = emb[seq_idx]
            seq_idx += 1
        return by_res, hidden_dim
    # Fallback: canonical-only mapping (legacy behavior).
    seq_idx = 0
    for chain in protein_chains:
        aa_res = [res for res in chain if _is_aa_res(res)]
        canon_res = [res for res in aa_res if AA3_TO_1.get(res.get_resname().strip().upper(), None) is not None]
        for res in canon_res:
            if seq_idx >= emb.shape[0]:
                break
            key = (res.get_parent().id, int(res.id[1]))
            by_res[key] = emb[seq_idx]
            seq_idx += 1
    return by_res, hidden_dim


def _standardize_esm_dim_array(arr: np.ndarray, target_dim: int) -> np.ndarray:
    if target_dim <= 0:
        return arr
    if arr.shape[-1] == target_dim:
        return arr
    if arr.shape[-1] > target_dim:
        proj = _build_esm_projection(int(arr.shape[-1]), int(target_dim), seed=0)
        return _apply_esm_projection(arr.astype(np.float32), proj)
    pad = np.zeros((arr.shape[0], target_dim - arr.shape[-1]), dtype=np.float32)
    return np.concatenate([arr.astype(np.float32), pad], axis=-1)


def _apply_esm_projection(arr: np.ndarray, proj: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    return (arr @ proj).astype(np.float32)


def _build_esm_projection(in_dim: int, out_dim: int, seed: int) -> np.ndarray:
    """
    Deterministic random orthonormal projection for ESM2 compression.
    Keeps variance roughly stable without training a new projector.
    """
    rng = np.random.default_rng(int(seed))
    mat = rng.standard_normal((int(in_dim), int(out_dim))).astype(np.float32)
    q, _ = np.linalg.qr(mat)
    if q.shape[1] >= out_dim:
        return q[:, :out_dim].astype(np.float32)
    # Fallback if QR returns fewer cols (rare)
    return q.astype(np.float32)


def _extract_serial_residue_map(pdb_file: Path):
    parser = PDBParser(QUIET=True)
    s = parser.get_structure("phys", str(pdb_file))
    model = next(s.get_models())
    serial_to_key = {}
    bfactor_by_serial = {}
    for atom in model.get_atoms():
        parent = atom.get_parent()
        chain_id = parent.get_parent().id
        resseq = int(parent.id[1])
        serial = int(atom.get_serial_number())
        serial_to_key[serial] = (chain_id, resseq)
        bfactor_by_serial[serial] = float(atom.get_bfactor())
    return serial_to_key, bfactor_by_serial


def _extract_bfactor_map(pdb_file: Path) -> Dict[int, float]:
    """Lightweight b-factor extractor: parse PDB only for serial -> bfactor.
    Avoids rebuilding the full serial_to_key mapping for derivative PDB files
    (electric, hydro, sasa) whose residue keys are identical to the base PDB."""
    parser = PDBParser(QUIET=True)
    s = parser.get_structure("bfac", str(pdb_file))
    model = next(s.get_models())
    return {int(atom.get_serial_number()): float(atom.get_bfactor()) for atom in model.get_atoms()}


def _renumber_atom_serials(model) -> int:
    """
    Renumber atom serials in-place to avoid PDBIO overflow from bad input serials.
    Returns total atom count.
    """
    serial = 1
    for atom in model.get_atoms():
        try:
            atom.set_serial_number(serial)
        except Exception:
            # Fallback for older Bio.PDB Atom implementations.
            atom.serial_number = serial
        serial += 1
    return serial - 1


def _normalize_chain_ids_for_pdb(model) -> Dict[str, str]:
    """
    PDB format only supports 1-char chain IDs. Remap longer IDs to safe 1-char IDs.
    Returns mapping {old_id: new_id}.
    """
    allowed = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    mapping: Dict[str, str] = {}
    used = set()
    for ch in model.get_chains():
        old = str(ch.id)
        if len(old) == 1 and old not in used:
            mapping[old] = old
            used.add(old)
            continue
        new = None
        for cand in allowed:
            if cand not in used:
                new = cand
                break
        if new is None:
            raise RuntimeError(
                f"too_many_chains_for_pdb_format:{len(list(model.get_chains()))}>={len(allowed)}"
            )
        mapping[old] = new
        ch.id = new
        used.add(new)
    return mapping


def _renumber_residue_ids(model) -> int:
    """
    Renumber protein residue IDs per chain to contiguous integers starting at 1.
    Returns total number of protein residues renumbered.
    """
    total = 0
    for ch in model.get_chains():
        # First pass: assign temporary negative IDs to avoid collisions.
        tmp_idx = -100000
        for res in ch:
            if not _is_aa_res(res):
                continue
            res.id = (" ", int(tmp_idx), " ")
            tmp_idx -= 1
        # Second pass: assign final contiguous IDs.
        idx = 1
        for res in ch:
            if not _is_aa_res(res):
                continue
            res.id = (" ", int(idx), " ")
            idx += 1
            total += 1
    return total


def _build_protein_only_model(model):
    """
    Construct a protein-only model to avoid chain ID and residue ID collisions.
    Delegates to ``_build_protein_model_from_keys`` with all AA residue keys.
    """
    all_keys = {(ch.id, int(r.id[1])) for ch in model.get_chains() for r in ch if _is_aa_res(r)}
    return _build_protein_model_from_keys(model, all_keys)


def _apply_pdbfixer(protein_pdb: Path) -> Optional[str]:
    """
    Run PDBFixer to add missing atoms/hydrogens to reduce pdb2pqr failures.
    Returns None on success, or error string on failure.
    """
    if not PDBFIXER_AVAILABLE or PDBFixer is None or PDBFile is None:
        return "pdbfixer_unavailable"
    try:
        fixer = PDBFixer(filename=str(protein_pdb))
        fixer.findMissingResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(pH=7.0)
        with open(protein_pdb, "w") as f:
            PDBFile.writeFile(fixer.topology, fixer.positions, f)
        return None
    except Exception as e:
        return f"pdbfixer_failed:{type(e).__name__}:{e}"


def _protein_chain_residues(model) -> Dict[str, List]:
    chains = {}
    for ch in model.get_chains():
        rr, _ = _collect_residue_atoms(ch, _is_aa_res)
        if rr:
            chains[ch.id] = rr
    return chains


def _residue_seq(reslist: List) -> str:
    seq = []
    for r in reslist:
        rn = r.get_resname().strip().upper()
        seq.append(AA3_TO_1.get(rn, "X"))
    return "".join(seq)


def _map_residues_by_chain(orig_model, fixed_model) -> Dict:
    """
    Build mapping from original residue keys (chain, resseq) to fixed residue keys
    using per-chain sequence alignment.
    """
    def _res_center(res):
        if "CA" in res:
            return np.asarray(res["CA"].coord, dtype=np.float32)
        return _residue_center(res)

    def _best_chain_match(seq, fixed_chain_seqs):
        best = None
        best_score = -1e9
        aligner = _get_pairwise_aligner()
        for cid, fseq in fixed_chain_seqs.items():
            if not fseq:
                continue
            score = aligner.score(seq, fseq)
            if score > best_score:
                best_score = score
                best = cid
        return best

    mapping = {}
    orig_chains = _protein_chain_residues(orig_model)
    fixed_chains = _protein_chain_residues(fixed_model)
    fixed_chain_seqs = {cid: _residue_seq(rr) for cid, rr in fixed_chains.items()}

    for chain_id, orig_res in orig_chains.items():
        seq1 = _residue_seq(orig_res)
        if not seq1:
            continue
        fixed_res = fixed_chains.get(chain_id)
        if not fixed_res:
            best_cid = _best_chain_match(seq1, fixed_chain_seqs)
            fixed_res = fixed_chains.get(best_cid) if best_cid else None
        if not fixed_res:
            continue
        seq2 = _residue_seq(fixed_res)
        if not seq2:
            continue
        aligner = _get_pairwise_aligner()
        mapped_orig = set()
        used_fixed = set()
        try:
            alns = aligner.align(seq1, seq2)
            if not alns:
                continue
            aln = alns[0]
            for (a_start, a_end), (b_start, b_end) in zip(aln.aligned[0], aln.aligned[1]):
                for i, j in zip(range(a_start, a_end), range(b_start, b_end)):
                    o = orig_res[i]
                    f = fixed_res[j]
                    ok = (o.get_parent().id, int(o.id[1]))
                    fk = (f.get_parent().id, int(f.id[1]))
                    mapping[ok] = fk
                    mapped_orig.add(ok)
                    used_fixed.add(fk)
        except OverflowError:
            matcher = SequenceMatcher(None, seq1, seq2)
            for a_start, b_start, size in matcher.get_matching_blocks():
                for i, j in zip(range(a_start, a_start + size), range(b_start, b_start + size)):
                    o = orig_res[i]
                    f = fixed_res[j]
                    ok = (o.get_parent().id, int(o.id[1]))
                    fk = (f.get_parent().id, int(f.id[1]))
                    mapping[ok] = fk
                    mapped_orig.add(ok)
                    used_fixed.add(fk)

        # Spatial fallback for unmapped residues with same AA identity.
        fixed_coords = []
        fixed_keys = []
        fixed_aa = []
        for fr in fixed_res:
            rn = fr.get_resname().strip().upper()
            fixed_coords.append(_res_center(fr))
            fixed_keys.append((fr.get_parent().id, int(fr.id[1])))
            fixed_aa.append(AA3_TO_1.get(rn, "X"))
        fixed_coords = np.asarray(fixed_coords, dtype=np.float32) if fixed_coords else np.zeros((0, 3), dtype=np.float32)

        for orr in orig_res:
            ok = (orr.get_parent().id, int(orr.id[1]))
            if ok in mapped_orig:
                continue
            aa = AA3_TO_1.get(orr.get_resname().strip().upper(), "X")
            if aa == "X" or fixed_coords.size == 0:
                continue
            ocenter = _res_center(orr)
            mask = [i for i, a in enumerate(fixed_aa) if a == aa and fixed_keys[i] not in used_fixed]
            if not mask:
                continue
            dists = np.linalg.norm(fixed_coords[mask] - ocenter[None, :], axis=1)
            best_idx = int(np.argmin(dists))
            best_dist = float(dists[best_idx])
            # Reject ambiguous matches.
            if len(dists) > 1:
                d2 = float(np.partition(dists, 1)[1])
                if d2 - best_dist < 0.5:
                    continue
            if best_dist <= 2.5:
                fk = fixed_keys[mask[best_idx]]
                mapping[ok] = fk
                used_fixed.add(fk)
    return mapping


def _compute_physics_by_residue_split(
    pdb_id: str,
    model,
    runtime_root: Path,
    apbs_exe: str,
    no_fallbacks: bool = False,
    verbose: bool = True,
):
    """
    Fallback for very large proteins that exceed PDB atom serial limits.
    Compute physics per protein chain and merge.
    """
    per_res_all = {}
    mapping_all = {}
    for ch in list(model.get_chains()):
        if not any(_is_aa_res(r) for r in ch):
            continue
        tmp_model = copy.deepcopy(model)
        for other in list(tmp_model.get_chains()):
            if other.id != ch.id:
                tmp_model.detach_child(other.id)
        chain_root = runtime_root / f"chain_{ch.id}"
        per_res, err, res_map = _compute_physics_by_residue(
            f"{pdb_id}_{ch.id}",
            tmp_model,
            chain_root,
            apbs_exe=apbs_exe,
            no_fallbacks=no_fallbacks,
            allow_split=False,
            verbose=verbose,
        )
        if err is not None:
            return None, f"split_chain_{ch.id}:{err}", mapping_all
        per_res_all.update(per_res)
        mapping_all.update(res_map)
    if not per_res_all:
        return None, "split_no_protein_chains", mapping_all
    return per_res_all, None, mapping_all


def _compute_physics_by_residue(
    pdb_id: str,
    model,
    runtime_root: Path,
    apbs_exe: str,
    no_fallbacks: bool = False,
    allow_split: bool = True,
    verbose: bool = True,
):
    if any(x is None for x in [calculate_electrostatics, calculate_hydrophobicity, run_freesasa, process_pqr_file, detect_pockets]):
        detail = ";".join(PHYSICS_IMPORT_ERRORS) if PHYSICS_IMPORT_ERRORS else "unknown_import_failure"
        return None, f"physics_modules_unavailable:{detail}", {}

    _silence_external_loggers()
    runtime_root.mkdir(parents=True, exist_ok=True)
    protein_pdb = runtime_root / f"{pdb_id}_protein.pdb"
    io = PDBIO()
    model_copy = _build_protein_only_model(model)
    io.set_structure(model_copy)
    try:
        atom_count = sum(1 for _ in model_copy.get_atoms())
        if allow_split and atom_count > 99999:
            return _compute_physics_by_residue_split(
                pdb_id, model, runtime_root, apbs_exe=apbs_exe, no_fallbacks=no_fallbacks, verbose=verbose
            )
        _renumber_residue_ids(model_copy)
        _normalize_chain_ids_for_pdb(model_copy)
        _renumber_atom_serials(model_copy)
        io.save(str(protein_pdb))
    except Exception as e:
        msg = str(e)
        if allow_split and (
            "exceeds PDB format limit" in msg
            or "Atom serial number" in msg
            or "too_many_chains_for_pdb_format" in msg
        ):
            return _compute_physics_by_residue_split(
                pdb_id, model, runtime_root, apbs_exe=apbs_exe, no_fallbacks=no_fallbacks, verbose=verbose
            )
        return None, f"protein_pdb_write_failed:{type(e).__name__}:{e}", {}

    # Apply PDBFixer to fix missing atoms/hydrogens before pdb2pqr/APBS.
    fixer_err = _apply_pdbfixer(protein_pdb)
    if fixer_err is not None:
        if fixer_err == "pdbfixer_unavailable":
            if verbose:
                print(f"[WARN] PDBFixer unavailable for {pdb_id}; continuing without fixer.", flush=True)
        else:
            return None, fixer_err, {}

    try:
        fixed_parser = PDBParser(QUIET=True)
        fixed_struct = fixed_parser.get_structure(f"{pdb_id}_fixed", str(protein_pdb))
        fixed_model = next(fixed_struct.get_models())
        physics_residue_map = _map_residues_by_chain(model, fixed_model)
    except Exception as e:
        return None, f"fixed_pdb_parse_failed:{type(e).__name__}:{e}", {}

    pqr_dir = runtime_root / "pqr"
    elec_dir = runtime_root / "electric"
    hydro_dir = runtime_root / "hydro"
    sasa_dir = runtime_root / "sasa"
    hbond_dir = runtime_root / "hbond"
    pocket_dir = runtime_root / "pocket"
    for d in [pqr_dir, elec_dir, hydro_dir, sasa_dir, hbond_dir, pocket_dir]:
        d.mkdir(parents=True, exist_ok=True)

    ok = calculate_electrostatics(protein_pdb, pqr_dir, elec_dir, apbs_exe)
    if not ok:
        return None, "apbs_failed", physics_residue_map
    elec_pdb = elec_dir / f"{protein_pdb.stem}_electric.pdb"
    pqr_file = pqr_dir / f"{protein_pdb.stem}.pqr"
    if not elec_pdb.exists() or not pqr_file.exists():
        return None, "apbs_outputs_missing", physics_residue_map

    hydro_pdb = hydro_dir / f"{protein_pdb.stem}_hydro.pdb"
    if not calculate_hydrophobicity(protein_pdb, hydro_pdb) or not hydro_pdb.exists():
        return None, "hydro_failed", physics_residue_map

    sasa_pdb = sasa_dir / f"{protein_pdb.stem}_sasa.pdb"
    run_freesasa(str(protein_pdb), str(sasa_pdb), verbose=False)
    if not sasa_pdb.exists():
        return None, "sasa_failed", physics_residue_map

    if not process_pqr_file(pqr_file, hbond_dir):
        return None, "hbond_failed", physics_residue_map
    hbond_pkl = hbond_dir / f"{protein_pdb.stem}_hbond.pkl"
    if not hbond_pkl.exists():
        return None, "hbond_output_missing", physics_residue_map

    pocket_atoms = set()
    try:
        if detect_pockets(protein_pdb, pocket_dir):
            pocket_pkl = pocket_dir / f"{protein_pdb.stem}_pocket_atoms.pkl"
            if pocket_pkl.exists():
                with open(pocket_pkl, "rb") as f:
                    pocket_atoms = set(int(x) for x in pickle.load(f))
            elif no_fallbacks:
                return None, "pocket_output_missing", physics_residue_map
        else:
            if no_fallbacks:
                return None, "pocket_failed", physics_residue_map
            print(f"[WARN] fpocket failed for {protein_pdb.stem}; continuing without pocket features.", flush=True)
    except Exception as e:
        if no_fallbacks:
            return None, f"pocket_error:{type(e).__name__}:{e}", physics_residue_map
        print(f"[WARN] fpocket error for {protein_pdb.stem}: {e}; continuing without pocket features.", flush=True)

    serial_to_key, _ = _extract_serial_residue_map(protein_pdb)
    # Use lightweight bfactor-only extractor for derivative PDBs to avoid
    # redundant full PDB parses (serial_to_key is identical across all).
    elec_by_serial = _extract_bfactor_map(elec_pdb)
    hydro_by_serial = _extract_bfactor_map(hydro_pdb)
    sasa_by_serial = _extract_bfactor_map(sasa_pdb)

    with open(hbond_pkl, "rb") as f:
        hb = pickle.load(f)
    donors = set(int(x) for x in hb.get("donors", set()))
    acceptors = set(int(x) for x in hb.get("acceptors", set()))
    per_res = {}
    for serial, key in serial_to_key.items():
        item = per_res.setdefault(
            key,
            {"elec": [], "hydro": [], "sasa": [], "n": 0, "donor_n": 0, "acceptor_n": 0, "pocket_n": 0},
        )
        item["n"] += 1
        item["elec"].append(float(elec_by_serial.get(serial, 0.0)))
        item["hydro"].append(float(hydro_by_serial.get(serial, 0.0)))
        item["sasa"].append(float(sasa_by_serial.get(serial, 0.0)))
        if serial in donors:
            item["donor_n"] += 1
        if serial in acceptors:
            item["acceptor_n"] += 1
        if serial in pocket_atoms:
            item["pocket_n"] += 1

    out = {}
    for key, v in per_res.items():
        n = max(1, int(v["n"]))
        elec_mean = float(np.mean(v["elec"])) if v["elec"] else 0.0
        hydro_mean = float(np.mean(v["hydro"])) if v["hydro"] else 0.0
        sasa_mean = float(np.mean(v["sasa"])) if v["sasa"] else 0.0
        out[key] = {
            "electric_n": float(np.tanh(elec_mean / 10.0)),
            "hydro_n": float((hydro_mean + 4.5) / 9.0),
            "sasa_n": float(min(max(sasa_mean / 80.0, 0.0), 1.0)),
            "donor_frac": float(v["donor_n"] / n),
            "acceptor_frac": float(v["acceptor_n"] / n),
            "pocket_frac": float(v["pocket_n"] / n),
        }
    return out, None, physics_residue_map


def _site_clusters_3d_surface(
    contact_res_keys,
    all_residue_centers,
    surface_keys,
    link_cutoff=8.0,
):
    """
    Build site clusters as 3D connected components over surface contact seeds.
    This allows one site to span multiple protein chains if geometrically contiguous.
    """
    seeds = [k for k in contact_res_keys if k in all_residue_centers and k in surface_keys]
    if not seeds:
        seeds = [k for k in contact_res_keys if k in all_residue_centers]
    if not seeds:
        return []

    n = len(seeds)
    centers = np.asarray([all_residue_centers[k] for k in seeds], dtype=np.float32)
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = _distance(centers[i], centers[j])
            if d <= link_cutoff:
                adj[i].append(j)
                adj[j].append(i)

    seen = [False] * n
    comps = []
    for i in range(n):
        if seen[i]:
            continue
        q = [i]
        seen[i] = True
        comp = set()
        while q:
            u = q.pop()
            comp.add(seeds[u])
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    q.append(v)
        comps.append(comp)
    return comps


def _build_patch_graph(
    model,
    protein_chains,
    dna_chain,
    cutoff_contact=5.0,
    patch_expand=8.0,
    esm2_by_res: Optional[Dict] = None,
    esm2_dim: int = 0,
    esm_fusion_mode: str = "separate",
    strict_mode: bool = False,
    esm_missing_policy: str = "drop",
    physics_by_res: Optional[Dict] = None,
    physics_residue_map: Optional[Dict] = None,
    include_contact_features: bool = True,
    per_site_samples: bool = False,
    enable_blind_hotspot: bool = False,
    blind_hotspot_topk: int = 0,
    blind_hotspot_seed_radius: float = 10.0,
    adsorption_regions: Optional[List[Dict]] = None,
    blind_hotspot_max_overlap: float = 0.0,
    dna_proximity_k: int = 12,
    output_mode: str = "positive_only",
    verbose: bool = True,
    log_prefix: str = "",
):
    prot_res = []
    prot_atoms = []
    for ch in protein_chains:
        rr, aa = _collect_residue_atoms(ch, _is_aa_res)
        prot_res.extend(rr)
        prot_atoms.extend(aa)
    dna_res, dna_atoms = _collect_residue_atoms(dna_chain, _is_dna_res)
    if not prot_atoms or not dna_atoms:
        return [], [], {}

    ns_prot_atom = NeighborSearch(prot_atoms)
    contact_rows = []
    contact_res_keys = set()

    nt_idx = 0
    for d_res in dna_res:
        nt_idx += 1
        for d_atom in d_res.get_atoms():
            d_atom_name = d_atom.get_name()
            d_atom_type = _dna_atom_type(d_atom_name)
            near_atoms = ns_prot_atom.search(d_atom.coord, cutoff_contact, level="A")
            best_by_res = {}
            for pa in near_atoms:
                p_res = pa.get_parent()
                p_chain = p_res.get_parent().id
                p_resseq = int(p_res.id[1])
                res_key = (p_chain, p_resseq)
                dd = _distance(d_atom.coord, pa.coord)
                prev = best_by_res.get(res_key)
                if prev is None or dd < prev[0]:
                    best_by_res[res_key] = (dd, pa, p_res)
            for (p_chain, p_resseq), (md, pa, p_res) in best_by_res.items():
                p_name = p_res.get_resname().strip().upper()
                min_atom_name = pa.get_name()
                protein_atom_type = "backbone" if min_atom_name in PROTEIN_BACKBONE_ATOMS else "sidechain"
                hbond_like = 0
                if float(md) <= 3.5:
                    if (p_name in DONOR_SET or p_name in ACCEPTOR_SET) and (d_atom.element in {"N", "O"}):
                        hbond_like = 1
                contact_rows.append(
                    {
                        "protein_chain": p_chain,
                        "protein_resseq": p_resseq,
                        "protein_resname": p_name,
                        "dna_chain": dna_chain.id,
                        "dna_nt_index": nt_idx,
                        "dna_atom_name": d_atom_name,
                        "dna_atom_type": d_atom_type,
                        "protein_atom_name": min_atom_name,
                        "protein_atom_type": protein_atom_type,
                        "distance_angstrom": round(md, 3),
                        "contact_flag": 1,
                        "hbond_like": int(hbond_like),
                    }
                )
                contact_res_keys.add((p_chain, p_resseq))

    if not contact_rows:
        return [], [], {}

    # Expand to patch residues around contact residues.
    all_residue_centers = {}
    surface_keys = set()
    for r in prot_res:
        key = (r.get_parent().id, int(r.id[1]))
        all_residue_centers[key] = _residue_center(r)
        if float(getattr(r, "sasa", 0.0)) > 5.0:
            surface_keys.add(key)
    contact_centers = [all_residue_centers[k] for k in contact_res_keys if k in all_residue_centers]
    if not contact_centers:
        return [], [], {}
    contact_centers = np.asarray(contact_centers, dtype=np.float32)

    patch_keys = set()
    if all_residue_centers:
        center_keys = list(all_residue_centers.keys())
        center_mat = np.asarray([all_residue_centers[k] for k in center_keys], dtype=np.float32)
        if _cdist is not None:
            min_d = _cdist(center_mat, contact_centers).min(axis=1)
        else:
            min_d = np.sqrt(((center_mat[:, None, :] - contact_centers[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        patch_keys = {center_keys[i] for i, d in enumerate(min_d) if float(d) <= float(patch_expand)}
    if not patch_keys:
        patch_keys = set(contact_res_keys)

    # Build site components in 3D surface continuity, potentially cross-chain.
    clusters = _site_clusters_3d_surface(
        contact_res_keys=contact_res_keys,
        all_residue_centers=all_residue_centers,
        surface_keys=surface_keys,
        link_cutoff=8.0,
    )
    if not clusters:
        return [], [], {}

    # Map residue object lookup
    lookup = {(r.get_parent().id, int(r.id[1])): r for r in prot_res}

    graphs = []
    meta_rows = []
    contacts_rows = []
    dna_seq = _extract_dna_seq(dna_chain)
    dna_trace = _dna_backbone_trace(dna_res)
    dna_base_centroids, dna_base_normals, dna_glyco_vecs, dna_base_valid = _dna_base_orientation(dna_res)
    dna_base_onehot = _dna_base_onehot(dna_res)
    chain_count = len({c.id for c in model.get_chains() if any(_is_dna_res(rr) for rr in c)})
    pchain_count = len({c.id for c in model.get_chains() if any(_is_aa_res(rr) for rr in c)})

    # Sequence-level fields reused across per-site samples.
    # Computed here (before _build_one_site) so the closure captures them safely.
    gc = (sum(1 for c in dna_seq if c in {"G", "C"}) / max(1, len(dna_seq))) if dna_seq else 0.0
    gtract = 0
    _run = 0
    for c in dna_seq:
        if c == "G":
            _run += 1
        else:
            if _run >= 3:
                gtract += 1
            _run = 0
    if _run >= 3:
        gtract += 1

    def _build_one_site(site_keys: set, site_name: str, site_contact_rows: List[Dict]):
        site_centers = np.asarray(
            [all_residue_centers[k] for k in site_keys if k in all_residue_centers], dtype=np.float32
        )
        if site_centers.size == 0:
            return None

        node_keys = []
        for k in sorted(patch_keys):
            if k not in lookup or k not in all_residue_centers:
                continue
            d = np.sqrt(((site_centers - all_residue_centers[k][None, :]) ** 2).sum(axis=1)).min()
            if d <= patch_expand:
                node_keys.append(k)
        if not node_keys:
            node_keys = [k for k in sorted(site_keys) if k in lookup]
        node_keys = sorted(node_keys, key=lambda x: (x[0], x[1]))
        if not node_keys:
            return None

        x_lock_list = []
        x_esm_list = []
        esm_valid_list = []
        pos_list = []
        for k in node_keys:
            res = lookup[k]
            rn = res.get_resname().strip().upper()
            oh = np.zeros(len(AA_3), dtype=np.float32)
            oh[AA_INDEX[rn]] = 1.0
            charge = CHARGE.get(rn, 0.0)
            hydro = (HYDRO.get(rn, 0.0) + 4.5) / 9.0
            donor = 1.0 if rn in DONOR_SET else 0.0
            acceptor = 1.0 if rn in ACCEPTOR_SET else 0.0
            aromatic = 1.0 if rn in AROMATIC_SET else 0.0
            sasa = float(getattr(res, "sasa", 0.0))
            sasa_n = min(sasa / 250.0, 1.0)
            surface = 1.0 if sasa > 5.0 else 0.0
            bfac = np.mean([float(a.get_bfactor()) for a in res.get_atoms()]) if list(res.get_atoms()) else 0.0
            bfac_n = min(max(bfac / 80.0, 0.0), 1.0)
            center = _residue_center(res)
            neigh = 0
            for kk in node_keys:
                if kk == k:
                    continue
                cc = all_residue_centers[kk]
                if _distance(center, cc) <= 8.0:
                    neigh += 1
            pocketness = 1.0 / (1.0 + neigh)
            if physics_by_res is not None:
                pv = physics_by_res.get(k, None)
                if pv is None and physics_residue_map:
                    mk = physics_residue_map.get(k)
                    if mk is not None:
                        pv = physics_by_res.get(mk, None)
                if pv is None:
                    if strict_mode:
                        return {"error": f"strict_mode_missing_physics_residue chain={k[0]} resseq={k[1]}"}
                else:
                    charge = float(pv["electric_n"])
                    hydro = float(pv["hydro_n"])
                    donor = float(pv["donor_frac"])
                    acceptor = float(pv["acceptor_frac"])
                    sasa_n = float(pv["sasa_n"])
                    pocketness = float(pv["pocket_frac"])
            lock_feat = np.concatenate(
                [
                    oh,
                    np.array([charge, hydro, donor, acceptor, aromatic, sasa_n, surface, bfac_n, pocketness], dtype=np.float32),
                ]
            )
            esm_feat = np.zeros((esm2_dim,), dtype=np.float32)
            if esm2_dim > 0:
                e = esm2_by_res.get(k, None) if esm2_by_res is not None else None
                if e is None:
                    if str(esm_missing_policy).lower() == "drop":
                        return {"error": f"strict_mode_missing_esm_residue chain={k[0]} resseq={k[1]}"}
                    esm_valid = 0.0
                else:
                    esm_feat = e.astype(np.float32)
                    esm_valid = 1.0
            else:
                esm_valid = 0.0
            x_lock_list.append(lock_feat)
            x_esm_list.append(esm_feat)
            esm_valid_list.append(esm_valid)
            pos_list.append(center)

        x_lock = np.asarray(x_lock_list, dtype=np.float32)
        x_lock_base = x_lock
        x_esm = (
            np.asarray(x_esm_list, dtype=np.float32)
            if esm2_dim > 0
            else np.zeros((len(node_keys), 0), dtype=np.float32)
        )
        esm_valid_mask = np.asarray(esm_valid_list, dtype=np.float32) if esm_valid_list else np.zeros((len(node_keys),), dtype=np.float32)
        pos = np.asarray(pos_list, dtype=np.float32)
        # Append compact local-geometry features to lock.
        if pos.shape[0] > 0:
            geo_feats = np.stack([_local_geom_features(pos, i, radius=8.0) for i in range(pos.shape[0])], axis=0)
            x_lock = np.concatenate([x_lock, geo_feats.astype(np.float32)], axis=1)
        if pos.size > 0:
            center = pos.mean(axis=0, keepdims=True).astype(np.float32)
        else:
            center = np.zeros((1, 3), dtype=np.float32)
        pos_centered = (pos - center).astype(np.float32)
        dna_trace_centered = (dna_trace - center).astype(np.float32) if dna_trace.size > 0 else dna_trace
        dna_base_centroids_centered = (
            (dna_base_centroids - center).astype(np.float32) if dna_base_centroids.size > 0 else dna_base_centroids
        )
        edge_index, edge_attr, local_frames, local_frame_mask = _build_pair_edges(
            pos_centered,
            cutoff=10.0,
            rbf_bins=32,
            rbf_high=None,  # auto -> cutoff
        )

        site_contact_key_set = {(r["protein_chain"], int(r["protein_resseq"])) for r in site_contact_rows}
        node_contact_mask = np.asarray([1.0 if k in site_contact_key_set else 0.0 for k in node_keys], dtype=np.float32)
        min_contact_dist = np.full((len(node_keys),), fill_value=20.0, dtype=np.float32)
        contact_min_by_key = {}
        for r in site_contact_rows:
            key = (r["protein_chain"], int(r["protein_resseq"]))
            current = contact_min_by_key.get(key, None)
            dd = float(r["distance_angstrom"])
            if current is None or dd < current:
                contact_min_by_key[key] = dd
        for idx, key in enumerate(node_keys):
            if key in contact_min_by_key:
                min_contact_dist[idx] = float(contact_min_by_key[key])

        if not include_contact_features:
            node_contact_mask = np.zeros_like(node_contact_mask, dtype=np.float32)
            min_contact_dist = np.full((len(node_keys),), fill_value=20.0, dtype=np.float32)

        dna_contact_mask = np.zeros((len(dna_res),), dtype=np.float32)
        for r in site_contact_rows:
            try:
                nt_idx = int(r.get("dna_nt_index", 0)) - 1
            except Exception:
                nt_idx = -1
            if 0 <= nt_idx < len(dna_contact_mask):
                dna_contact_mask[nt_idx] = 1.0
        dna_contact_ratio = float(dna_contact_mask.mean()) if dna_contact_mask.size > 0 else 0.0

        dists = [r["distance_angstrom"] for r in site_contact_rows]
        if not dists:
            return None
        rn_list = [r["protein_resname"] for r in site_contact_rows]
        interface_res = {(r["protein_chain"], r["protein_resseq"]) for r in site_contact_rows}
        pos_frac = sum(1 for r in rn_list if r in {"ARG", "LYS", "HIS"}) / max(1, len(rn_list))
        neg_frac = sum(1 for r in rn_list if r in {"ASP", "GLU"}) / max(1, len(rn_list))
        aromatic_frac = sum(1 for r in rn_list if r in AROMATIC_SET) / max(1, len(rn_list))
        polar_frac = sum(1 for r in rn_list if r in DONOR_SET or r in ACCEPTOR_SET) / max(1, len(rn_list))
        base_contacts = sum(1 for r in site_contact_rows if str(r.get("dna_atom_type", "")) == "base")
        backbone_contacts = sum(1 for r in site_contact_rows if str(r.get("dna_atom_type", "")) == "backbone")
        sidechain_contacts = sum(1 for r in site_contact_rows if str(r.get("protein_atom_type", "")) == "sidechain")
        hbond_like_contacts = sum(1 for r in site_contact_rows if int(r.get("hbond_like", 0)) == 1)
        base_contact_ratio = base_contacts / max(1, len(site_contact_rows))
        backbone_contact_ratio = backbone_contacts / max(1, len(site_contact_rows))
        sidechain_contact_ratio = sidechain_contacts / max(1, len(site_contact_rows))
        hbond_like_ratio = hbond_like_contacts / max(1, len(site_contact_rows))
        esm_missing_ratio = float(1.0 - (esm_valid_mask.mean() if esm_valid_mask.size > 0 else 1.0))

        iface_idx = np.where(node_contact_mask > 0.5)[0]
        iface_pos = pos_centered[iface_idx] if len(iface_idx) > 0 else np.zeros((0, 3), dtype=np.float32)
        flatness = _pca_flatness_score(iface_pos)
        dist_spread = max(0.0, float(sum(dists) / len(dists)) - float(min(dists)))
        dist_spread_n = _clip01(dist_spread / 4.0)

        # Last 9 base lock channels are: [charge, hydro, donor, acceptor, aromatic, sasa_n, surface, bfac_n, pocketness]
        if x_lock_base.shape[1] >= 9 and len(iface_idx) > 0:
            ext = x_lock_base[iface_idx, -9:]
            charge_feat_mean = float(np.mean(ext[:, 0]))
            hydro_feat_mean = _clip01(float(np.mean(ext[:, 1])))
            donor_mean = _clip01(float(np.mean(ext[:, 2])))
            acceptor_mean = _clip01(float(np.mean(ext[:, 3])))
            bfac_mean = _clip01(float(np.mean(ext[:, 7])))
            pocket_mean = _clip01(float(np.mean(ext[:, 8])))
        else:
            charge_feat_mean = 0.0
            hydro_feat_mean = 0.0
            donor_mean = 0.0
            acceptor_mean = 0.0
            bfac_mean = 0.0
            pocket_mean = 0.0

        charge_pos = _clip01((charge_feat_mean + 1.0) / 2.0)
        positive_patch_score = _clip01(0.7 * pos_frac + 0.3 * charge_pos)
        hydrophobic_patch_score = _clip01(0.6 * hydro_feat_mean + 0.4 * aromatic_frac)
        positive_flat_patch_score = _clip01(positive_patch_score * flatness)
        na_binding_motif_proxy = _clip01(
            0.35 * positive_patch_score + 0.25 * donor_mean + 0.15 * acceptor_mean + 0.15 * pocket_mean + 0.10 * flatness
        )
        idr_flex_proxy = _clip01(0.55 * bfac_mean + 0.25 * dist_spread_n + 0.20 * (1.0 - hydrophobic_patch_score))
        offtarget_risk_score = _clip01(
            0.30 * positive_flat_patch_score
            + 0.25 * hydrophobic_patch_score
            + 0.25 * na_binding_motif_proxy
            + 0.20 * idr_flex_proxy
        )

        # ------ DNA proximity features (full DNA, no cutting) ------
        site_res_objs = [lookup[k] for k in site_keys if k in lookup]
        dna_prox = _compute_dna_proximity_features(
            site_residues=site_res_objs,
            dna_residues=dna_res,
            dna_proximity_k=dna_proximity_k,
        )

        # ------ Site shape descriptors (PCA + SASA) ------
        site_shape = _compute_site_shape_descriptors(
            site_residues=site_res_objs,
        )

        # ------ Mating geometry (site ↔ DNA zone) ------
        mating_geom = _compute_mating_geometry(
            site_residues=site_res_objs,
            dna_residues=dna_res,
            proximity_zone_indices=dna_prox["proximity_zone_indices"],
        )

        dna_base_valid_ratio = float(dna_base_valid.mean()) if dna_base_valid.size > 0 else 0.0
        info = {
            "site_id": site_name,
            "site_component_count": len(clusters),
            "site_chain_count": len({k[0] for k in site_keys}),
            "dna_sequence": dna_seq,
            "protein_chain_count": pchain_count,
            "dna_chain_count": chain_count,
            "num_contacts": len(site_contact_rows),
            "interface_residue_count": len(interface_res),
            "min_contact_distance_angstrom": round(min(dists), 3),
            "mean_contact_distance_angstrom": round(sum(dists) / len(dists), 3),
            "contact_density_per_nt": round(len(site_contact_rows) / max(1, len(dna_seq)), 4),
            "dna_length": len(dna_seq),
            "gc_content": round(gc, 4),
            "g_tract_count": int(gtract),
            "pos_residue_fraction": round(pos_frac, 4),
            "neg_residue_fraction": round(neg_frac, 4),
            "aromatic_residue_fraction": round(aromatic_frac, 4),
            "polar_residue_fraction": round(polar_frac, 4),
            "base_contact_ratio": round(base_contact_ratio, 4),
            "backbone_contact_ratio": round(backbone_contact_ratio, 4),
            "sidechain_contact_ratio": round(sidechain_contact_ratio, 4),
            "hbond_like_ratio": round(hbond_like_ratio, 4),
            "dna_contact_ratio": round(dna_contact_ratio, 4),
            "esm_missing_ratio": round(esm_missing_ratio, 4),
            "dna_base_valid_ratio": round(dna_base_valid_ratio, 4),
            "dna_base_onehot_dim": int(dna_base_onehot.shape[1]) if dna_base_onehot.ndim == 2 else 0,
            "site_flatness_pca": round(flatness, 4),
            "interface_bfactor_norm_mean": round(bfac_mean, 4),
            "interface_distance_spread_norm": round(dist_spread_n, 4),
            "positive_patch_score": round(positive_patch_score, 4),
            "positive_flat_patch_score": round(positive_flat_patch_score, 4),
            "hydrophobic_patch_score": round(hydrophobic_patch_score, 4),
            "na_binding_motif_proxy": round(na_binding_motif_proxy, 4),
            "idr_flex_proxy": round(idr_flex_proxy, 4),
            "offtarget_risk_score": round(offtarget_risk_score, 4),
            "patch_node_count": int(x_lock.shape[0]),
            "lock_feature_dim": int(x_lock.shape[1]),
            "esm_feature_dim": int(x_esm.shape[1]),
            "edge_feature_dim": int(edge_attr.shape[1]) if edge_attr.ndim == 2 else 0,
            "esm_fusion_mode": esm_fusion_mode,
            "physics_mode": "atom_tools" if physics_by_res is not None else "proxy",
            # --- DNA proximity features ---
            "proximity_zone_seq": dna_prox["proximity_zone_seq"],
            "proximity_zone_indices": dna_prox["proximity_zone_indices"].tolist(),
            "proximity_zone_dists": [round(float(d), 4) for d in dna_prox["proximity_zone_dists"]],
            "dna_proximity_k": dna_prox["dna_proximity_k"],
            "proximity_zone_start": int(dna_prox.get("proximity_zone_start", -1)),
            "proximity_zone_end": int(dna_prox.get("proximity_zone_end", -1)),
            "proximity_topk_indices": dna_prox["proximity_topk_indices"].tolist(),
            # --- Site shape descriptors ---
            **site_shape,
            # --- Mating geometry ---
            **mating_geom,
        }
        if esm_fusion_mode == "concat" and x_esm.shape[1] > 0:
            x = np.concatenate([x_lock, x_esm], axis=1).astype(np.float32)
        else:
            x = x_lock.astype(np.float32)
        graph = {
            "site_id": site_name,
            "x": torch.tensor(x, dtype=torch.float32),
            "x_lock": torch.tensor(x_lock, dtype=torch.float32),
            "x_esm": torch.tensor(x_esm, dtype=torch.float32),
            "esm_valid_mask": torch.tensor(esm_valid_mask, dtype=torch.float32),
            "pos": torch.tensor(pos_centered, dtype=torch.float32),
            "edge_index": torch.tensor(edge_index, dtype=torch.long),
            "edge_attr": torch.tensor(edge_attr, dtype=torch.float32),
            "local_frames": torch.tensor(local_frames, dtype=torch.float32),
            "local_frame_mask": torch.tensor(local_frame_mask, dtype=torch.float32),
            "dna_backbone_pos": torch.tensor(dna_trace_centered, dtype=torch.float32),
            "node_contact_mask": torch.tensor(node_contact_mask, dtype=torch.float32),
            "node_min_contact_dist": torch.tensor(min_contact_dist, dtype=torch.float32),
            "dna_proximity_mask": torch.tensor(dna_prox["proximity_mask"], dtype=torch.float32),
            "dna_proximity_topk_mask": torch.tensor(dna_prox["proximity_topk_mask"], dtype=torch.float32),
            "dna_contact_mask": torch.tensor(dna_contact_mask, dtype=torch.float32),
            "dna_base_centroid": torch.tensor(dna_base_centroids_centered, dtype=torch.float32),
            "dna_base_normal": torch.tensor(dna_base_normals, dtype=torch.float32),
            "dna_glyco_vec": torch.tensor(dna_glyco_vecs, dtype=torch.float32),
            "dna_base_valid_mask": torch.tensor(dna_base_valid, dtype=torch.float32),
            "dna_base_onehot": torch.tensor(dna_base_onehot, dtype=torch.float32),
        }
        return {"graph": graph, "meta": info}

    # NOTE: gc / gtract are computed earlier (before _build_one_site)
    # to ensure the closure captures them safely.

    if per_site_samples:
        # Multi-site mode: each 3D cluster is a separate site (S1, S2, ...).
        if str(output_mode).lower() != "hotspot_only":
            for idx, comp in enumerate(clusters, start=1):
                site_name = f"S{idx}"
                site_key_set = set(comp)
                site_contact_rows = [
                    r for r in contact_rows if (r["protein_chain"], int(r["protein_resseq"])) in site_key_set
                ]
                built = _build_one_site(site_key_set, site_name, site_contact_rows)
                if isinstance(built, dict) and "error" in built:
                    return [], [], built
                if built is None:
                    continue
                graphs.append(built["graph"])
                mm = dict(built["meta"])
                mm["site_origin"] = "contact_cluster"
                mm["is_blind_hotspot"] = 0
                mm["adsorption_seed_score"] = 0.0
                mm["adsorption_region_rank"] = 0
                meta_rows.append(mm)
                contacts_rows.append((site_name, site_contact_rows))

        if str(output_mode).lower() != "positive_only" and enable_blind_hotspot and int(blind_hotspot_topk) > 0:
            dna_atom_coords = (
                np.asarray([a.coord for a in dna_atoms], dtype=np.float32) if dna_atoms else np.zeros((0, 3), dtype=np.float32)
            )

            existing_contact_union = set()
            for comp in clusters:
                existing_contact_union.update(set(comp))

            def _emit_blind_site(site_key_set, site_name, seed_score: float, rank_idx: int):
                site_contact_rows = []
                for k in sorted(site_key_set):
                    r = lookup[k]
                    c = all_residue_centers[k]
                    if dna_atom_coords.size > 0:
                        dmin = float(np.sqrt(((dna_atom_coords - c[None, :]) ** 2).sum(axis=1)).min())
                    else:
                        dmin = 20.0
                    site_contact_rows.append(
                        {
                            "protein_chain": k[0],
                            "protein_resseq": int(k[1]),
                            "protein_resname": r.get_resname().strip().upper(),
                            "dna_chain": dna_chain.id,
                            "dna_nt_index": 0,
                            "distance_angstrom": round(float(dmin), 3),
                            "contact_flag": 0,
                        }
                    )
                built = _build_one_site(site_key_set, site_name, site_contact_rows)
                if isinstance(built, dict) and "error" in built:
                    return False
                if built is None:
                    return False
                mm = dict(built["meta"])
                mm["site_origin"] = "adsorption_surface"
                mm["is_blind_hotspot"] = 1
                mm["adsorption_seed_score"] = round(float(seed_score), 4)
                mm["adsorption_region_rank"] = int(rank_idx)
                graphs.append(built["graph"])
                meta_rows.append(mm)
                contacts_rows.append((site_name, site_contact_rows))
                return True

            emitted = 0
            if adsorption_regions:
                for rank_idx, reg in enumerate(adsorption_regions, start=1):
                    if emitted >= int(blind_hotspot_topk):
                        break
                    site_key_set = set(reg.get("region_keys", []))
                    if not site_key_set:
                        continue
                    ov = len(site_key_set.intersection(existing_contact_union)) / float(
                        max(1, len(site_key_set.union(existing_contact_union)))
                    )
                    if ov > float(blind_hotspot_max_overlap):
                        continue
                    site_name = f"BH{emitted + 1}"
                    if _emit_blind_site(site_key_set, site_name, float(reg.get("seed_score", 0.0)), rank_idx):
                        emitted += 1
            else:
                def _blind_seed_score(res_key):
                    res = lookup.get(res_key, None)
                    if res is None:
                        return 0.0
                    return _adsorption_seed_score(res_key, res, physics_by_res=physics_by_res)

                scored_surface = [
                    (k, _blind_seed_score(k)) for k in sorted(surface_keys) if k in lookup and k in all_residue_centers
                ]
                scored_surface = sorted(scored_surface, key=lambda x: x[1], reverse=True)

                blind_seeds = []
                for k, s in scored_surface:
                    if s <= 0.0:
                        continue
                    c = all_residue_centers[k]
                    too_close = False
                    for kk, _ in blind_seeds:
                        if _distance(c, all_residue_centers[kk]) <= float(blind_hotspot_seed_radius):
                            too_close = True
                            break
                    if too_close:
                        continue
                    blind_seeds.append((k, s))
                    if len(blind_seeds) >= int(blind_hotspot_topk):
                        break

                for bi, (seed_key, seed_score) in enumerate(blind_seeds, start=1):
                    seed_center = all_residue_centers[seed_key]
                    site_key_set = set()
                    for k in sorted(surface_keys):
                        if k not in all_residue_centers or k not in lookup:
                            continue
                        if _distance(seed_center, all_residue_centers[k]) <= patch_expand:
                            site_key_set.add(k)
                    if not site_key_set:
                        continue
                    ov = len(site_key_set.intersection(existing_contact_union)) / float(
                        max(1, len(site_key_set.union(existing_contact_union)))
                    )
                    if ov > float(blind_hotspot_max_overlap):
                        continue
                    site_name = f"BH{bi}"
                    if _emit_blind_site(site_key_set, site_name, float(seed_score), bi):
                        emitted += 1
    else:
        if str(output_mode).lower() == "hotspot_only":
            return [], [], {}
        union_site_keys = set()
        for comp in clusters:
            union_site_keys.update(comp)
        built = _build_one_site(union_site_keys, "S0", contact_rows)
        if isinstance(built, dict) and "error" in built:
            return [], [], built
        if built is None:
            return [], [], {}
        graphs.append(built["graph"])
        mm = dict(built["meta"])
        mm["site_origin"] = "contact_cluster"
        mm["is_blind_hotspot"] = 0
        mm["adsorption_seed_score"] = 0.0
        mm["adsorption_region_rank"] = 0
        meta_rows.append(mm)
        contacts_rows.append(("S0", contact_rows))

    return graphs, meta_rows, {"contact_rows": contact_rows, "contacts_rows_by_site": contacts_rows}


def build_dataset(
    input_dir: Path,
    output_dir: Path,
    dataset_type: str,
    max_files: int,
    sample_strategy: str,
    seed: int,
    cutoff: float,
    esm2_model: str,
    esm2_device: str,
    esm_fusion_mode: str,
    esm2_precomputed_dir: Optional[Path],
    esm_backend: str,
    esm2_target_dim: int,
    strict_physics: bool,
    use_physics_tools: bool,
    apbs_exe: str,
    cleanup_runtime_physics: bool,
    resume: bool,
    skip_pdb_ids: Optional[set] = None,
    skip_physics_failures: bool = False,
    esm_missing_policy: str = "drop",
    num_shards: int = 1,
    shard_index: int = 0,
    enable_blind_hotspot: bool = False,
    blind_hotspot_topk: int = 0,
    blind_hotspot_seed_radius: float = 10.0,
    progress_every: int = 25,
    physics_retry_attempts: int = 2,
    allow_proxy_on_physics_failure: bool = True,
    max_proxy_ratio: float = 1.0,
    memory_cleanup_every: int = 20,
    cuda_empty_cache_every: int = 20,
    dna_proximity_k: int = 12,
    output_mode: str = "positive_only",
    pdb_id_filter: Optional[List[str]] = None,
    no_fallbacks: bool = True,
    verbose: bool = True,
    include_contact_features: bool = True,
    large_protein_policy: str = "local",
    max_physics_atoms: int = 70000,
    max_physics_residues: int = 6000,
    physics_local_radius: float = 15.0,
    physics_buffer_radius: float = 5.0,
    physics_min_fragment_len: int = 8,
    physics_min_total_res: int = 50,
    physics_fragment_pad: int = 3,
    max_hard_skip_atoms: int = 120000,
    max_hard_skip_residues: int = 10000,
):
    random.seed(seed)
    # Strict DNA-only mode is enforced by design.
    strict_mode = True
    parser = MMCIFParser(QUIET=True)
    input_dir = load_config().pipeline_input("lock_features", input_dir)
    out_graphs = output_dir / "graphs"
    out_splits = output_dir / "splits"
    progress_dir = output_dir / "progress"
    progress_pdb_dir = progress_dir / "pdb"
    done_ids_path = progress_dir / "processed_pdb_ids.txt"
    out_graphs.mkdir(parents=True, exist_ok=True)
    out_splits.mkdir(parents=True, exist_ok=True)
    progress_pdb_dir.mkdir(parents=True, exist_ok=True)

    if not resume:
        shutil.rmtree(progress_dir, ignore_errors=True)
        progress_pdb_dir.mkdir(parents=True, exist_ok=True)

    all_files = iter_structure_files(input_dir, formats=("mmcif",))
    if pdb_id_filter:
        wanted = {str(x).strip().upper() for x in pdb_id_filter if str(x).strip()}
        if wanted:
            all_files = [p for p in all_files if structure_id(p).upper() in wanted]
    if skip_pdb_ids:
        skip_set = {str(x).strip().upper() for x in skip_pdb_ids if str(x).strip()}
        if skip_set:
            all_files = [p for p in all_files if structure_id(p).upper() not in skip_set]
    if max_files <= 0:
        files = all_files
    else:
        if str(sample_strategy).lower() == "random":
            rng_files = random.Random(seed)
            if max_files >= len(all_files):
                files = list(all_files)
            else:
                files = sorted(rng_files.sample(all_files, k=max_files))
        else:
            files = all_files[:max_files]
    num_shards = max(1, int(num_shards))
    shard_index = int(shard_index)
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"Invalid shard_index={shard_index} for num_shards={num_shards}")
    if num_shards > 1:
        files = [f for i, f in enumerate(files) if (i % num_shards) == shard_index]
    esm_encoder = None
    esm2_active = False
    esm2_source = "disabled"
    # ESM2 is always used — initialize the appropriate backend.
    if esm_backend == "precomputed" and esm2_precomputed_dir is not None and esm2_precomputed_dir.exists():
        esm2_source = "precomputed"
        errors = []
    elif esm_backend == "fair_esm":
        try:
            esm_encoder = _FairESMEncoder(model_name=esm2_model, device=esm2_device)
            esm2_active = True
            esm2_source = "fair_esm"
        except Exception as e:
            errors = [{"pdb_id": "GLOBAL", "stage": "esm2_init", "error": str(e)}]
            print(f"[WARN] ESM2 init failed: {e}")
        else:
            errors = []
    elif esm_backend == "transformers":
        try:
            esm_encoder = _ESM2Encoder(model_name=esm2_model, device=esm2_device)
            esm2_active = True
            esm2_source = "transformers"
        except Exception as e:
            errors = [{"pdb_id": "GLOBAL", "stage": "esm2_init", "error": str(e)}]
            print(f"[WARN] ESM2 init failed: {e}")
        else:
            errors = []
    else:
        errors = [{"pdb_id": "GLOBAL", "stage": "esm2_init", "error": f"invalid_or_unavailable_backend:{esm_backend}"}]
        print(f"[WARN] ESM2 init failed: invalid_or_unavailable_backend:{esm_backend}")
    esm2_dim = int(esm_encoder.hidden_dim) if esm_encoder is not None else 0
    metadata_rows = []
    contact_rows = []
    done_ids = set()
    if resume and progress_pdb_dir.exists():
        loaded_ckpt = 0
        for ckpt_file in sorted(progress_pdb_dir.glob("*.pkl")):
            try:
                rec = pickle.load(open(ckpt_file, "rb"))
                metadata_rows.extend(rec.get("metadata_rows", []))
                contact_rows.extend(rec.get("contact_rows", []))
                errors.extend(rec.get("errors", []))
                status = rec.get("status")
                if status is None:
                    status = "ok" if not rec.get("errors") else "error"
                if status == "ok" or (skip_physics_failures and status == "fatal_physics"):
                    done_ids.add(str(rec.get("pdb_id", ckpt_file.stem)).upper())
                loaded_ckpt += 1
            except Exception as e:
                errors.append({"pdb_id": ckpt_file.stem.upper(), "stage": "resume_load", "error": str(e)})
        print(f"[RESUME] loaded_pdb_checkpoints={loaded_ckpt} done_ids={len(done_ids)}")
        # Rebuild done_ids_path to drop previously errored entries.
        with done_ids_path.open("w", encoding="utf-8") as f:
            for pid in sorted(done_ids):
                f.write(f"{pid}\n")

    def _is_fatal_physics_error(err_msg: str) -> bool:
        msg = str(err_msg)
        return any(token in msg for token in ["apbs_failed", "pocket_failed"])

    def _save_pdb_checkpoint(pdb_id: str, meta_rows_local, contact_rows_local, errors_local):
        status = "ok" if not errors_local else "error"
        if errors_local and skip_physics_failures:
            if all(
                (e.get("stage") == "physics_tools" and _is_fatal_physics_error(e.get("error", "")))
                for e in errors_local
            ):
                status = "fatal_physics"
        rec = {
            "pdb_id": pdb_id,
            "metadata_rows": meta_rows_local,
            "contact_rows": contact_rows_local,
            "errors": errors_local,
            "status": status,
        }
        ckpt_path = progress_pdb_dir / f"{pdb_id}.pkl"
        with open(ckpt_path, "wb") as f:
            pickle.dump(rec, f)
        if status in {"ok", "fatal_physics"} and pdb_id not in done_ids:
            with done_ids_path.open("a", encoding="utf-8") as f:
                f.write(f"{pdb_id}\n")
            done_ids.add(pdb_id)
    stats = {
        "total_files": len(files),
        "num_shards": int(num_shards),
        "shard_index": int(shard_index),
        "parse_ok_files": 0,
        "files_with_no_protein_chain": 0,
        "files_with_no_dna_chain": 0,
        "files_with_rna_chain": 0,
        "files_with_no_valid_pairs": 0,
        "total_pairs_examined": 0,
        "valid_pairs_with_contacts": 0,
        "dna_chains_without_contact": 0,
        "files_with_dna_no_contact": 0,
    }
    adsorption_region_total = 0

    total_files = len(files)
    progress_every = int(max(1, progress_every))
    memory_cleanup_every = int(max(1, memory_cleanup_every))
    cuda_empty_cache_every = int(max(1, cuda_empty_cache_every))
    for file_idx, cif in enumerate(files, start=1):
        pdb_id = structure_id(cif).upper()
        if resume and pdb_id in done_ids:
            if file_idx == 1 or file_idx == total_files or (file_idx % progress_every == 0):
                print(f"[RESUME] ({file_idx}/{total_files}) skip {pdb_id}")
            continue
        if file_idx == 1 or file_idx == total_files or (file_idx % progress_every == 0):
            _log(
                f"PROGRESS ({file_idx}/{total_files}) {pdb_id} "
                f"ok_files={stats['parse_ok_files']} samples={len(metadata_rows)} errors={len(errors)}",
                verbose,
            )
        _log(f"[0] Reading raw data {cif.name}", verbose)
        errors_start_idx = len(errors)
        metadata_rows_local = []
        contact_rows_local = []
        total_sites_for_pdb = 0
        try:
            s = parse_structure(cif, pdb_id, parser)
            model = next(s.get_models())
            stats["parse_ok_files"] += 1

            chains = list(model.get_chains())
            rna_chains = [c for c in chains if any(_is_rna_res(r) for r in c)]
            if rna_chains:
                # Record presence of RNA chains, but do NOT skip the whole PDB.
                stats["files_with_rna_chain"] += 1
            prot_chains = [c for c in chains if any(_is_aa_res(r) for r in c)]
            dna_chains = [c for c in chains if any(_is_dna_res(r) for r in c)]
            if not prot_chains:
                stats["files_with_no_protein_chain"] += 1
                errors.append({"pdb_id": pdb_id, "stage": "chain_detect", "error": "no_protein_chain"})
                _log(f"SKIP!! {pdb_id}: no protein chain", verbose)
                _save_pdb_checkpoint(pdb_id, [], [], errors[errors_start_idx:])
                continue
            if not dna_chains:
                stats["files_with_no_dna_chain"] += 1
                errors.append({"pdb_id": pdb_id, "stage": "chain_detect", "error": "no_dna_chain"})
                _log(f"SKIP!! {pdb_id}: no DNA chain", verbose)
                _save_pdb_checkpoint(pdb_id, [], [], errors[errors_start_idx:])
                continue

            # Large protein handling: optionally skip or localize all downstream work.
            prot_res_count = sum(1 for ch in prot_chains for res in ch if _is_aa_res(res))
            prot_atom_count = sum(1 for ch in prot_chains for _ in ch.get_atoms())
            if (max_hard_skip_atoms and prot_atom_count > int(max_hard_skip_atoms)) or (
                max_hard_skip_residues and prot_res_count > int(max_hard_skip_residues)
            ):
                errors.append(
                    {
                        "pdb_id": pdb_id,
                        "stage": "chain_detect",
                        "error": f"protein_hard_skip atoms={prot_atom_count} residues={prot_res_count}",
                    }
                )
                _log(f"SKIP!! {pdb_id}: protein_hard_skip", verbose)
                _save_pdb_checkpoint(pdb_id, [], [], errors[errors_start_idx:])
                continue

            model_for_features = model
            local_model_active = False
            if str(large_protein_policy).lower() == "local" and (
                (int(max_physics_atoms) > 0 and prot_atom_count > int(max_physics_atoms))
                or (int(max_physics_residues) > 0 and prot_res_count > int(max_physics_residues))
            ):
                keys, sel_err = _select_local_protein_keys(
                    model,
                    radius=float(physics_local_radius),
                    buffer_radius=float(physics_buffer_radius),
                    min_fragment_len=int(physics_min_fragment_len),
                    min_total_res=int(physics_min_total_res),
                    fragment_pad=int(physics_fragment_pad),
                )
                if sel_err is not None:
                    errors.append(
                        {
                            "pdb_id": pdb_id,
                            "stage": "chain_detect",
                            "error": f"local_selection_failed:{sel_err}",
                        }
                    )
                    _log(f"SKIP!! {pdb_id}: local_selection_failed:{sel_err}", verbose)
                    _save_pdb_checkpoint(pdb_id, [], [], errors[errors_start_idx:])
                    continue
                model_for_features = _build_protein_model_from_keys(model, keys)
                prot_chains = list(model_for_features.get_chains())
                local_model_active = True

            # compute SASA on selected protein model
            sr = ShrakeRupley()
            sr.compute(model_for_features, level="R")

            _log(f"[1] Processing {pdb_id} protein-level", verbose)
            # Build prot_atoms_all from FULL model's protein chains so that
            # DNA chain contact detection is not affected by local-model pruning.
            full_prot_chains = [c for c in model.get_chains() if any(_is_aa_res(r) for r in c)]
            prot_atoms_all = []
            for ch in full_prot_chains:
                _, atoms = _collect_residue_atoms(ch, _is_aa_res)
                if atoms:
                    prot_atoms_all.extend(atoms)
            esm2_by_res = {}
            physics_by_res = None
            physics_residue_map = {}
            phys_root = None
            if use_physics_tools:
                phys_root = output_dir / "runtime_physics" / pdb_id
                attempts = max(1, int(physics_retry_attempts))
                phys_err = None
                physics_by_res = None
                physics_residue_map = {}
                # Large protein handling: full / local / skip
                model_for_physics = model_for_features if local_model_active else model
                if not local_model_active:
                    prot_res_count = sum(1 for ch in prot_chains for res in ch if _is_aa_res(res))
                    prot_atom_count = len(prot_atoms_all)
                    large = (
                        (int(max_physics_atoms) > 0 and prot_atom_count > int(max_physics_atoms))
                        or (int(max_physics_residues) > 0 and prot_res_count > int(max_physics_residues))
                    )
                    if large:
                        if str(large_protein_policy).lower() == "skip":
                            errors.append(
                                {
                                    "pdb_id": pdb_id,
                                    "stage": "physics_tools",
                                    "error": f"protein_too_large atoms={prot_atom_count} residues={prot_res_count}",
                                }
                            )
                            _log(f"ERROR !! {pdb_id} physics_tools protein_too_large", verbose)
                            continue
                        if str(large_protein_policy).lower() == "local":
                            keys, sel_err = _select_local_protein_keys(
                                model,
                                radius=float(physics_local_radius),
                                buffer_radius=float(physics_buffer_radius),
                                min_fragment_len=int(physics_min_fragment_len),
                                min_total_res=int(physics_min_total_res),
                                fragment_pad=int(physics_fragment_pad),
                            )
                            if sel_err is not None:
                                errors.append(
                                    {
                                        "pdb_id": pdb_id,
                                        "stage": "physics_tools",
                                        "error": f"local_selection_failed:{sel_err}",
                                    }
                                )
                                _log(f"ERROR !! {pdb_id} physics_tools local_selection_failed:{sel_err}", verbose)
                                continue
                            model_for_physics = _build_protein_model_from_keys(model, keys)
                for att in range(1, attempts + 1):
                    physics_by_res, phys_err, physics_residue_map = _compute_physics_by_residue(
                        pdb_id,
                        model_for_physics,
                        phys_root,
                        apbs_exe=apbs_exe,
                        no_fallbacks=bool(no_fallbacks),
                        verbose=bool(verbose),
                    )
                    if phys_err is None:
                        break
                    if att < attempts:
                        print(f"ERROR !! physics retry {pdb_id} attempt={att}/{attempts} err={phys_err}", flush=True)
                        try:
                            if phys_root.exists():
                                shutil.rmtree(phys_root, ignore_errors=True)
                        except Exception:
                            pass
                if phys_err is not None:
                    errors.append(
                        {
                            "pdb_id": pdb_id,
                            "stage": "physics_tools",
                            "error": f"{phys_err};attempts={attempts}",
                        }
                    )
                    _log(f"ERROR !! {pdb_id} physics_tools {phys_err}", verbose)
                    # strict_physics: always fail this pdb
                    # no_fallbacks: always fail this pdb
                    # allow_proxy_on_physics_failure=False: also fail this pdb
                    if strict_physics or bool(no_fallbacks) or (not bool(allow_proxy_on_physics_failure)):
                        continue
                    physics_by_res = None
            adsorption_regions = []
            if enable_blind_hotspot:
                adsorption_regions = _build_adsorption_regions(
                    prot_chains,
                    physics_by_res=physics_by_res,
                    seed_radius=float(blind_hotspot_seed_radius),
                    patch_expand=8.0,
                )
                adsorption_region_total += int(len(adsorption_regions))
            if esm2_source == "precomputed" and esm2_precomputed_dir is not None:
                esm2_file = esm2_precomputed_dir / f"{pdb_id}_esm2.pt"
                if esm2_file.exists():
                    try:
                        rec = torch.load(esm2_file, weights_only=False)
                        emb = rec.get("embedding", None) if isinstance(rec, dict) else None
                        if emb is None:
                            errors.append({"pdb_id": pdb_id, "stage": "esm2_precomputed", "error": "missing_embedding_key"})
                            _log(f"ERROR !! {pdb_id} esm2_precomputed missing_embedding_key", verbose)
                        else:
                            esm2_by_res, dim_local = _build_esm2_by_residue_from_precomputed(prot_chains, emb)
                            if dim_local > 0:
                                esm2_dim = esm2_target_dim if esm2_target_dim > 0 else dim_local
                                esm2_active = True
                    except Exception as e:
                        errors.append({"pdb_id": pdb_id, "stage": "esm2_precomputed", "error": str(e)})
                        _log(f"ERROR !! {pdb_id} esm2_precomputed {e}", verbose)
                else:
                    errors.append({"pdb_id": pdb_id, "stage": "esm2_precomputed", "error": "no_esm2_file"})
                    _log(f"ERROR !! {pdb_id} esm2_precomputed no_esm2_file", verbose)
                    if strict_mode:
                        esm2_by_res = {}
            elif esm2_active and esm_encoder is not None:
                try:
                    esm2_by_res, dim_local = _build_esm2_by_residue(prot_chains, esm_encoder)
                    if dim_local > 0 and esm2_dim == 0:
                        esm2_dim = esm2_target_dim if esm2_target_dim > 0 else dim_local
                except Exception as e:
                    can_fallback = (
                        (not bool(no_fallbacks))
                        and _is_cuda_oom_error(e)
                        and str(getattr(esm_encoder, "device", "cpu")) != "cpu"
                    )
                    if can_fallback:
                        fallback_err = _esm_fallback_to_cpu(esm_encoder)
                        if fallback_err is None:
                            errors.append(
                                {
                                    "pdb_id": pdb_id,
                                    "stage": "esm2_embed",
                                    "error": f"cuda_oom_fallback_to_cpu:{str(e)}",
                                }
                            )
                            _log(f"ERROR !! {pdb_id} esm2_embed cuda_oom_fallback_to_cpu", verbose)
                            try:
                                esm2_by_res, dim_local = _build_esm2_by_residue(prot_chains, esm_encoder)
                                if dim_local > 0 and esm2_dim == 0:
                                    esm2_dim = esm2_target_dim if esm2_target_dim > 0 else dim_local
                            except Exception as e2:
                                errors.append({"pdb_id": pdb_id, "stage": "esm2_embed", "error": str(e2)})
                                _log(f"ERROR !! {pdb_id} esm2_embed {e2}", verbose)
                                esm2_by_res = {}
                        else:
                            errors.append(
                                {
                                    "pdb_id": pdb_id,
                                    "stage": "esm2_embed",
                                    "error": f"cuda_oom_fallback_failed:{fallback_err}",
                                }
                            )
                            _log(f"ERROR !! {pdb_id} esm2_embed cuda_oom_fallback_failed:{fallback_err}", verbose)
                            esm2_by_res = {}
                    else:
                        errors.append({"pdb_id": pdb_id, "stage": "esm2_embed", "error": str(e)})
                        _log(f"ERROR !! {pdb_id} esm2_embed {e}", verbose)
                        esm2_by_res = {}

            # Standardize or project per-residue ESM dims to a fixed width for batching.
            if esm2_dim > 0 and esm2_by_res:
                keys = list(esm2_by_res.keys())
                mat = np.stack([np.asarray(esm2_by_res[k], dtype=np.float32) for k in keys], axis=0)
                orig_dim = int(mat.shape[1])
                target_dim = int(esm2_target_dim) if int(esm2_target_dim) > 0 else orig_dim
                if target_dim < orig_dim:
                    proj = _build_esm_projection(orig_dim, target_dim, seed=seed)
                    mat = _apply_esm_projection(mat, proj)
                    esm2_dim = target_dim
                elif target_dim > orig_dim:
                    mat = _standardize_esm_dim_array(mat, target_dim=target_dim)
                    esm2_dim = target_dim
                else:
                    mat = _standardize_esm_dim_array(mat, target_dim=orig_dim)
                    esm2_dim = orig_dim
                esm2_by_res = {k: mat[i] for i, k in enumerate(keys)}
            for dc in dna_chains:
                ok_dna, seq_dna, bad_tokens = _is_strict_dna_chain(dc)
                has_rna = any(_is_rna_res(r) for r in dc)
                if has_rna:
                    _log(f"SKIP!! {pdb_id} DNA Chain {dc.id}: RNA residues present", verbose)
                    continue
                if not ok_dna:
                    errors.append(
                        {
                            "pdb_id": pdb_id,
                            "stage": "dna_filter",
                            "chain": dc.id,
                            "error": f"non_ATCG_dna_chain tokens={','.join(bad_tokens) if bad_tokens else 'EMPTY'}",
                        }
                    )
                    _log(f"SKIP!! {pdb_id} DNA Chain {dc.id}: non-ATCG", verbose)
                    if strict_mode:
                        continue
                # Skip DNA chains that are not in contact with the protein.
                _, dna_atoms = _collect_residue_atoms(dc, _is_dna_res)
                if not _has_contact_between_atoms(prot_atoms_all, dna_atoms, cutoff):
                    stats["dna_chains_without_contact"] += 1
                    _log(f"SKIP!! {pdb_id} DNA Chain {dc.id}: no protein contact", verbose)
                    continue
                contactable_chain_seen = True
                _log(f"[2] Processing {pdb_id} DNA Chain {dc.id}", verbose)
                stats["total_pairs_examined"] += 1
                if strict_mode and str(esm_missing_policy).lower() == "drop" and not esm2_by_res:
                    errors.append(
                        {
                            "pdb_id": pdb_id,
                            "stage": "strict_mode",
                            "chain": dc.id,
                            "error": "missing_esm_features_for_sample",
                        }
                    )
                    _log(f"ERROR !! {pdb_id} DNA Chain {dc.id} missing_esm_features_for_sample", verbose)
                    continue
                # Biological site definition is cross-chain by 3D surface continuity.
                graphs, meta_local, aux = _build_patch_graph(
                    model,
                    prot_chains,
                    dc,
                    cutoff_contact=cutoff,
                    patch_expand=8.0,
                    esm2_by_res=esm2_by_res,
                    esm2_dim=esm2_dim,
                    esm_fusion_mode=esm_fusion_mode,
                    strict_mode=strict_mode,
                    esm_missing_policy=str(esm_missing_policy),
                    physics_by_res=physics_by_res,
                    physics_residue_map=physics_residue_map,
                    include_contact_features=bool(include_contact_features),
                    per_site_samples=True,
                    enable_blind_hotspot=bool(enable_blind_hotspot),
                    blind_hotspot_topk=int(blind_hotspot_topk),
                    blind_hotspot_seed_radius=float(blind_hotspot_seed_radius),
                    adsorption_regions=adsorption_regions,
                    blind_hotspot_max_overlap=0.0,
                    dna_proximity_k=int(dna_proximity_k),
                    output_mode=str(output_mode),
                    verbose=bool(verbose),
                    log_prefix=f"{pdb_id} DNA Chain {dc.id}",
                )
                if not graphs:
                    if isinstance(aux, dict) and aux.get("error"):
                        errors.append({"pdb_id": pdb_id, "stage": "strict_mode", "chain": dc.id, "error": aux["error"]})
                        _log(f"ERROR !! {pdb_id} DNA Chain {dc.id} {aux['error']}", verbose)
                    continue
                stats["valid_pairs_with_contacts"] += 1
                file_ok = True

                total_sites_for_pdb = total_sites_for_pdb + len(graphs)
                for g, m in zip(graphs, meta_local):
                    sid = f"{_safe_token(pdb_id)}_all_{_safe_token(dc.id).lower()}_{_safe_token(g['site_id'])}"
                    dna_key = f"{_safe_token(pdb_id)}::{_safe_token(dc.id).lower()}"
                    row = {
                        "sample_id": sid,
                        "pdb_id": pdb_id,
                        "protein_chain": "ALL",
                        "dna_chain": dc.id,
                        "dna_key": dna_key,
                        "site_id": g["site_id"],
                        "quality_score": 1.0,
                    }
                    row.update(m)
                    if dataset_type in {"pretrain_v2", "finetune_v2"}:
                        row["site_class"] = "other"
                    metadata_rows.append(row)
                    metadata_rows_local.append(row)

                    # save graph
                    gobj = {
                        "sample_id": sid,
                        "pdb_id": pdb_id,
                        "x": g["x"],
                        "pos": g["pos"],
                        "edge_index": g["edge_index"],
                        "edge_attr": g["edge_attr"],
                        "x_lock": g["x_lock"],
                        "x_esm": g["x_esm"],
                        "esm_valid_mask": g["esm_valid_mask"],
                        "local_frames": g["local_frames"],
                        "local_frame_mask": g["local_frame_mask"],
                        "dna_backbone_pos": g["dna_backbone_pos"],
                        "node_contact_mask": g["node_contact_mask"],
                        "node_min_contact_dist": g["node_min_contact_dist"],
                        "dna_proximity_mask": g["dna_proximity_mask"],
                        "dna_proximity_topk_mask": g["dna_proximity_topk_mask"],
                        "dna_contact_mask": g["dna_contact_mask"],
                        "dna_base_centroid": g["dna_base_centroid"],
                        "dna_base_normal": g["dna_base_normal"],
                        "dna_glyco_vec": g["dna_glyco_vec"],
                        "dna_base_valid_mask": g["dna_base_valid_mask"],
                        "dna_base_onehot": g["dna_base_onehot"],
                    }
                    torch.save(gobj, out_graphs / f"{sid}.pt")

                    # contact rows for this site
                    is_blind = int(row.get("is_blind_hotspot", 0))
                    for site_id, site_rows in aux["contacts_rows_by_site"]:
                        if site_id != g["site_id"]:
                            continue
                        for rr in site_rows:
                            rr2 = dict(rr)
                            rr2["sample_id"] = sid
                            if dataset_type in {"pretrain_v2", "finetune_v2"}:
                                rr2["is_target_site"] = 0 if is_blind else 1
                            contact_rows.append(rr2)
                            contact_rows_local.append(rr2)
                _log(f"==== Finish DNA Chain {dc.id} ({len(graphs)} sites) ====", verbose)

            if not file_ok:
                if contactable_chain_seen:
                    stats["files_with_no_valid_pairs"] += 1
                    errors.append({"pdb_id": pdb_id, "stage": "pair_contact", "error": "no_contact_pairs"})
                    _log(f"ERROR !! {pdb_id} no_contact_pairs", verbose)
                else:
                    stats["files_with_dna_no_contact"] += 1
            if contactable_chain_seen:
                _log(f"==== Finish {pdb_id} Positive ({total_sites_for_pdb} sites) ====", verbose)
            if cleanup_runtime_physics and phys_root is not None and phys_root.exists():
                try:
                    shutil.rmtree(phys_root, ignore_errors=True)
                except Exception as cleanup_err:
                    errors.append({"pdb_id": pdb_id, "stage": "cleanup", "error": str(cleanup_err)})
        except Exception as e:
            errors.append({"pdb_id": pdb_id, "stage": "parse", "error": str(e)})
        finally:
            errors_local = errors[errors_start_idx:]
            _save_pdb_checkpoint(pdb_id, metadata_rows_local, contact_rows_local, errors_local)
            # Long-run memory hygiene for large multi-shard preprocessing.
            if (file_idx % memory_cleanup_every) == 0:
                gc.collect()
            if (file_idx % cuda_empty_cache_every) == 0:
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    if not metadata_rows:
        rep_fail = _build_processing_report(
            stats=stats,
            sample_count=0,
            contact_row_count=0,
            adsorption_region_total=adsorption_region_total,
            enable_blind_hotspot=enable_blind_hotspot,
            lock_feature_dim=-1,
            esm_feature_dim=0,
            edge_feature_dim=0,
            esm2_active=esm2_active,
            esm2_dim=esm2_dim,
            esm2_target_dim=esm2_target_dim,
            esm2_source=esm2_source,
            esm_backend=esm_backend,
            esm_missing_policy=esm_missing_policy,
            strict_mode=strict_mode,
            strict_physics=strict_physics,
            use_physics_tools=use_physics_tools,
            apbs_exe=apbs_exe,
            esm_fusion_mode=esm_fusion_mode,
            sample_strategy=sample_strategy,
        )
        (output_dir / "processing_report.json").write_text(json.dumps(rep_fail, indent=2), encoding="utf-8")
        _write_errors_csv(errors, output_dir / "errors.csv")
        # Hotspot-only runs or sharded/sliced runs are allowed to yield zero samples.
        if str(output_mode) == "hotspot_only" or int(num_shards) > 1 or int(max_files) > 0 or pdb_id_filter:
            _log("WARN!! No samples generated for this shard/filter; wrote report and returning.", verbose)
            return
        raise RuntimeError("No samples generated.")
    df_meta = pd.DataFrame(metadata_rows).drop_duplicates(subset=["sample_id"])
    df_contact = pd.DataFrame(contact_rows)
    df_meta.to_parquet(output_dir / "metadata.parquet", index=False)
    df_contact.to_parquet(output_dir / "contacts.parquet", index=False)
    if "is_blind_hotspot" in df_meta.columns:
        if "site_origin" in df_meta.columns:
            pos_mask = (df_meta["is_blind_hotspot"].astype(int) == 0) & (
                df_meta["site_origin"].astype(str) == "contact_cluster"
            )
        else:
            pos_mask = df_meta["is_blind_hotspot"].astype(int) == 0
        df_pos = df_meta[pos_mask].copy()
    else:
        df_pos = df_meta.copy()
    df_pos["negative_sample_ids"] = [[] for _ in range(len(df_pos))]
    df_pos.to_parquet(output_dir / "positive_samples.parquet", index=False)

    # deterministic splits
    sids = sorted(df_meta["sample_id"].tolist())
    rng = random.Random(seed)
    rng.shuffle(sids)
    n = len(sids)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    tr = sids[:n_train]
    va = sids[n_train : n_train + n_val]
    te = sids[n_train + n_val :]
    out_splits.mkdir(parents=True, exist_ok=True)
    (out_splits / "train.txt").write_text("\n".join(tr) + ("\n" if tr else ""), encoding="utf-8")
    (out_splits / "val.txt").write_text("\n".join(va) + ("\n" if va else ""), encoding="utf-8")
    (out_splits / "test.txt").write_text("\n".join(te) + ("\n" if te else ""), encoding="utf-8")

    rep = _build_processing_report(
        stats=stats,
        sample_count=len(df_meta),
        contact_row_count=len(df_contact),
        adsorption_region_total=adsorption_region_total,
        enable_blind_hotspot=enable_blind_hotspot,
        lock_feature_dim=int(df_meta["lock_feature_dim"].iloc[0]) if "lock_feature_dim" in df_meta.columns else -1,
        esm_feature_dim=int(df_meta["esm_feature_dim"].iloc[0]) if "esm_feature_dim" in df_meta.columns else 0,
        edge_feature_dim=int(df_meta["edge_feature_dim"].iloc[0]) if "edge_feature_dim" in df_meta.columns else 0,
        esm2_active=esm2_active,
        esm2_dim=esm2_dim,
        esm2_target_dim=esm2_target_dim,
        esm2_source=esm2_source,
        esm_backend=esm_backend,
        esm_missing_policy=esm_missing_policy,
        strict_mode=strict_mode,
        strict_physics=strict_physics,
        use_physics_tools=use_physics_tools,
        apbs_exe=apbs_exe,
        esm_fusion_mode=esm_fusion_mode,
        sample_strategy=sample_strategy,
    )
    if "physics_mode" in df_meta.columns:
        phys_counts = df_meta["physics_mode"].astype(str).value_counts(dropna=False).to_dict()
        atom_n = int(phys_counts.get("atom_tools", 0))
        proxy_n = int(phys_counts.get("proxy", 0))
        total_n = int(max(1, atom_n + proxy_n))
        proxy_ratio = float(proxy_n / total_n)
        rep["physics_mode_counts"] = {str(k): int(v) for k, v in phys_counts.items()}
        rep["physics_atom_tools_count"] = atom_n
        rep["physics_proxy_count"] = proxy_n
        rep["physics_proxy_ratio"] = round(proxy_ratio, 6)
        rep["physics_retry_attempts"] = int(max(1, physics_retry_attempts))
        rep["allow_proxy_on_physics_failure"] = bool(allow_proxy_on_physics_failure)
        rep["max_proxy_ratio"] = float(max_proxy_ratio)
    (output_dir / "processing_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    # Always write error log for debugging traceability.
    _write_errors_csv(errors, output_dir / "errors.csv")

    print(f"[OK] samples={len(df_meta)} contacts={len(df_contact)} files={len(files)}")
    print(
        f"[OK] parse_success_rate={rep['parse_success_rate']} pair_contact_success_rate={rep['pair_contact_success_rate']} lock_feature_dim={rep['lock_feature_dim']}"
    )
    if "physics_proxy_ratio" in rep:
        print(
            f"[OK] physics atom_tools={rep.get('physics_atom_tools_count', 0)} "
            f"proxy={rep.get('physics_proxy_count', 0)} proxy_ratio={rep.get('physics_proxy_ratio', 0.0)}"
        )
    print(f"[OK] output={output_dir}")
    if use_physics_tools and "physics_proxy_ratio" in rep:
        if float(rep["physics_proxy_ratio"]) > float(max_proxy_ratio):
            raise RuntimeError(
                f"physics proxy ratio too high: {rep['physics_proxy_ratio']:.4f} > max_proxy_ratio={float(max_proxy_ratio):.4f}"
            )


def main():
    ap = argparse.ArgumentParser(description="Build lock-feature dataset from raw CIF protein-DNA complexes.")
    ap.add_argument("--input_dir", default=None, help="Directory or dataset name from configs/archive.toml.")
    ap.add_argument("--output_dir", default="03_training_data/pretrain_v1_lock")
    ap.add_argument("--dataset_type", default="pretrain_v1", choices=["pretrain_v1", "pretrain_v2", "finetune_v2"])
    ap.add_argument("--max_files", type=int, default=50, help="<=0 means process all input CIF files.")
    ap.add_argument("--sample_strategy", choices=["first", "random"], default="first")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cutoff", type=float, default=5.0)
    ap.add_argument("--dna_proximity_k", type=int, default=12, help="Number of closest DNA nucleotides to mark as the proximity zone for each site.")
    ap.add_argument("--esm2_model", default="facebook/esm2_t30_150M_UR50D")
    ap.add_argument("--esm2_device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--esm2_precomputed_dir", default="")
    ap.add_argument("--esm_backend", default="fair_esm", choices=["precomputed", "fair_esm", "transformers"])
    ap.add_argument("--esm2_target_dim", type=int, default=64)
    ap.add_argument("--esm_missing_policy", default="drop", choices=["drop", "mask"])
    ap.add_argument("--strict_physics", action="store_true")
    ap.add_argument(
        "--apbs_exe",
        default=str(Path(__file__).resolve().parents[2] / "third_party/APBS-3.0.0_Windows/bin/apbs.exe"),
    )
    ap.add_argument("--esm_fusion_mode", default="separate", choices=["separate", "concat"])
    ap.add_argument("--include_contact_features", action="store_true")
    ap.add_argument("--exclude_contact_features", dest="include_contact_features", action="store_false")
    ap.set_defaults(include_contact_features=True)
    ap.add_argument("--cleanup_runtime_physics", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--enable_blind_hotspot", action="store_true")
    ap.add_argument("--blind_hotspot_topk", type=int, default=2)
    ap.add_argument("--blind_hotspot_seed_radius", type=float, default=10.0)
    ap.add_argument(
        "--output_mode",
        choices=["positive_only", "hotspot_only", "all"],
        default="positive_only",
        help="positive_only: real contact sites; hotspot_only: adsorption sites only; all: both.",
    )
    ap.add_argument(
        "--pdb_id_filter",
        default="",
        help="Comma-separated PDB IDs to process (optional).",
    )
    ap.add_argument(
        "--pdb_id_filter_file",
        default="",
        help="File with PDB IDs (one per line) to process.",
    )
    ap.add_argument("--progress_every", type=int, default=25)
    ap.add_argument("--physics_retry_attempts", type=int, default=2)
    ap.add_argument("--allow_proxy_on_physics_failure", action="store_true")
    ap.add_argument("--disallow_proxy_on_physics_failure", dest="allow_proxy_on_physics_failure", action="store_false")
    ap.set_defaults(allow_proxy_on_physics_failure=True)
    ap.add_argument("--no_fallbacks", action="store_true", help="Disable any proxy/fallback behavior.")
    ap.add_argument("--allow_fallbacks", dest="no_fallbacks", action="store_false")
    ap.set_defaults(no_fallbacks=True)
    ap.add_argument("--max_proxy_ratio", type=float, default=0.5, help="If physics is enabled, fail when proxy ratio exceeds this threshold.")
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
    ap.add_argument("--memory_cleanup_every", type=int, default=20, help="Run Python GC every N processed CIF files.")
    ap.add_argument("--cuda_empty_cache_every", type=int, default=20, help="Run torch.cuda.empty_cache() every N processed CIF files.")
    ap.add_argument("--verbose", action="store_true", help="Enable detailed progress logs.")
    ap.add_argument("--quiet", dest="verbose", action="store_false", help="Disable detailed progress logs.")
    ap.set_defaults(verbose=True)
    args = ap.parse_args()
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

    build_dataset(
        input_dir=args.input_dir,
        output_dir=Path(args.output_dir),
        dataset_type=args.dataset_type,
        max_files=args.max_files,
        sample_strategy=args.sample_strategy,
        seed=args.seed,
        cutoff=args.cutoff,
        esm2_model=args.esm2_model,
        esm2_device=args.esm2_device,
        esm_fusion_mode=args.esm_fusion_mode,
        esm2_precomputed_dir=Path(args.esm2_precomputed_dir) if args.esm2_precomputed_dir else None,
        esm_backend=args.esm_backend,
        esm2_target_dim=args.esm2_target_dim,
        strict_physics=args.strict_physics,
        use_physics_tools=True,
        apbs_exe=args.apbs_exe,
        cleanup_runtime_physics=args.cleanup_runtime_physics,
        resume=args.resume,
        skip_pdb_ids=None,
        skip_physics_failures=False,
        esm_missing_policy=args.esm_missing_policy,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        enable_blind_hotspot=args.enable_blind_hotspot,
        blind_hotspot_topk=args.blind_hotspot_topk,
        blind_hotspot_seed_radius=args.blind_hotspot_seed_radius,
        progress_every=args.progress_every,
        physics_retry_attempts=args.physics_retry_attempts,
        allow_proxy_on_physics_failure=args.allow_proxy_on_physics_failure,
        max_proxy_ratio=args.max_proxy_ratio,
        memory_cleanup_every=args.memory_cleanup_every,
        cuda_empty_cache_every=args.cuda_empty_cache_every,
        dna_proximity_k=args.dna_proximity_k,
        output_mode=args.output_mode,
        pdb_id_filter=pdb_filter,
        no_fallbacks=args.no_fallbacks,
        verbose=args.verbose,
        include_contact_features=args.include_contact_features,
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


if __name__ == "__main__":
    main()
