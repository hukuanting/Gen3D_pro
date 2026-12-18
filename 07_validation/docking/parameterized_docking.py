import os
import sys
import argparse
import hashlib
import numpy as np
import math
import json
import traceback
import time
from pathlib import Path
import re

# CRITICAL FIX: Prevent OpenMP runtime conflict on Windows
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import openmm as mm
from openmm import app
from openmm import unit
from pdbfixer import PDBFixer

def _random_rotation_matrix(rng):
    """Generate a random 3D rotation matrix."""
    u1, u2, u3 = rng.random(3)
    q1 = math.sqrt(1 - u1) * math.sin(2 * math.pi * u2)
    q2 = math.sqrt(1 - u1) * math.cos(2 * math.pi * u2)
    q3 = math.sqrt(u1) * math.sin(2 * math.pi * u3)
    q4 = math.sqrt(u1) * math.cos(2 * math.pi * u3)
    # Quaternion to rotation matrix
    return np.array([
        [1 - 2*(q3*q3 + q4*q4), 2*(q2*q3 - q1*q4),     2*(q2*q4 + q1*q3)],
        [2*(q2*q3 + q1*q4),     1 - 2*(q2*q2 + q4*q4), 2*(q3*q4 - q1*q2)],
        [2*(q2*q4 - q1*q3),     2*(q3*q4 + q1*q2),     1 - 2*(q2*q2 + q3*q3)]
    ])

def _place_ligand_away(protein_pos, ligand_pos, rng, offset_nm, min_dist_nm=0.22):
    """Rotate/translate ligand and return positions and min distance to protein."""
    rot = _random_rotation_matrix(rng)
    lig_centered = ligand_pos - ligand_pos.mean(axis=0)
    lig_rot = lig_centered @ rot.T
    direction = rng.normal(size=3)
    direction = direction / (np.linalg.norm(direction) + 1e-8)
    new_pos = lig_rot + protein_pos.mean(axis=0) + direction * offset_nm
    # compute min distance (nm)
    diff = protein_pos[:, None, :] - new_pos[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    min_dist = float(np.sqrt(d2.min()))
    return new_pos, min_dist

def _load_structure(path):
    ext = Path(path).suffix.lower()
    if ext in ['.cif', '.mmcif']:
        pdbx = app.PDBxFile(str(path))
        return pdbx.topology, pdbx.positions
    pdb = app.PDBFile(str(path))
    return pdb.topology, pdb.positions

def _find_binding_site_residues(complex_top, complex_pos, cutoff_nm=0.8):
    dna_residue_names = {
        'DA', 'DC', 'DG', 'DT', 'DU',
        'DA5', 'DC5', 'DG5', 'DT5',
        'DA3', 'DC3', 'DG3', 'DT3',
        'A', 'C', 'G', 'T', 'U',
        'ADE', 'CYT', 'GUA', 'THY'
    }
    lig_atom_idx = []
    prot_atom_idx = []
    for atom in complex_top.atoms():
        res_name = atom.residue.name.strip().upper()
        if res_name in dna_residue_names:
            lig_atom_idx.append(atom.index)
        else:
            prot_atom_idx.append(atom.index)
    if not lig_atom_idx or not prot_atom_idx:
        return set(), None

    lig_pos = np.array(complex_pos.value_in_unit(unit.nanometers))[lig_atom_idx]
    prot_pos = np.array(complex_pos.value_in_unit(unit.nanometers))[prot_atom_idx]
    diff = prot_pos[:, None, :] - lig_pos[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    min_d = np.sqrt(d2.min(axis=1))
    close_prot_idx = [prot_atom_idx[i] for i, d in enumerate(min_d) if d <= cutoff_nm]

    binding_res = set()
    for atom in complex_top.atoms():
        if atom.index in close_prot_idx:
            chain_id = atom.residue.chain.id
            res_id = atom.residue.id
            res_name = atom.residue.name
            binding_res.add((chain_id, res_id, res_name))
    site_center = lig_pos.mean(axis=0)
    return binding_res, site_center

def _is_dna_residue(res_name):
    return res_name.strip().upper() in {
        'DA', 'DC', 'DG', 'DT', 'DU',
        'DA5', 'DC5', 'DG5', 'DT5', 'DU5',
        'DA3', 'DC3', 'DG3', 'DT3', 'DU3',
        'A', 'C', 'G', 'T', 'U',
        'ADE', 'CYT', 'GUA', 'THY', 'URA'
    }

def _atom_element(atom):
    element = getattr(atom.element, "symbol", None)
    if element:
        return element.upper()
    name = atom.name.strip().upper()
    return name[0] if name else ""

def _residue_key(atom):
    res = atom.residue
    chain_id = res.chain.id or "?"
    return f"{chain_id}:{res.id}:{res.name}"

def _stable_seed(text):
    digest = hashlib.sha256(str(text).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)

def _clip01(value):
    return float(np.clip(float(value), 0.0, 1.0))

def _sigmoid(value):
    value = float(np.clip(value, -60.0, 60.0))
    return 1.0 / (1.0 + math.exp(-value))

def _parse_residue_keys(residue_keys):
    if not residue_keys:
        return set()
    parsed = set()
    for raw in re.split(r"[;,\s]+", str(residue_keys)):
        token = raw.strip()
        if not token:
            continue
        token = token.split("(")[0].strip()
        match = re.match(r"^([^:]+):(.+)$", token)
        if match:
            chain_id = match.group(1).strip() or "?"
            res_id = match.group(2).strip()
            if chain_id and res_id:
                parsed.add((chain_id, res_id))
    return parsed

def _residue_matches(residue, residue_keys):
    chain_id = residue.chain.id or "?"
    res_id = str(residue.id).strip()
    return (chain_id, res_id) in residue_keys

def _center_from_atom_indices(positions, indices):
    if not indices:
        return None
    pos_nm = np.array(positions.value_in_unit(unit.nanometers))
    return pos_nm[list(indices)].mean(axis=0)

def _site_center_from_residue_keys(topology, positions, residue_keys_text):
    residue_keys = _parse_residue_keys(residue_keys_text)
    if not residue_keys:
        return None, []
    atom_indices = []
    labels = []
    for residue in topology.residues():
        if not _residue_matches(residue, residue_keys):
            continue
        labels.append(f"{residue.chain.id or '?'}:{residue.id}:{residue.name}")
        for atom in residue.atoms():
            if _atom_element(atom) != "H":
                atom_indices.append(atom.index)
    center = _center_from_atom_indices(positions, atom_indices)
    return center, labels

def _ca_position_map(topology, positions):
    pos_nm = np.array(positions.value_in_unit(unit.nanometers))
    out = {}
    for atom in topology.atoms():
        if atom.name == "CA":
            key = (atom.residue.chain.id or "?", str(atom.residue.id).strip())
            out[key] = pos_nm[atom.index]
    return out

def _align_point_by_common_ca(source_topology, source_positions, target_topology, target_positions, point):
    source_map = _ca_position_map(source_topology, source_positions)
    target_map = _ca_position_map(target_topology, target_positions)
    common = sorted(set(source_map) & set(target_map))
    if len(common) < 3:
        return None, 0
    P = np.array([source_map[key] for key in common], dtype=float)
    Q = np.array([target_map[key] for key in common], dtype=float)
    R, t = _kabsch_align(P, Q)
    return (point @ R.T) + t, len(common)

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HIP": "H",
    "HID": "H", "HIE": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V", "CYX": "C", "CYM": "C",
}

def _ordered_standard_ca(topology, positions):
    pos_nm = np.array(positions.value_in_unit(unit.nanometers))
    out = []
    for atom in topology.atoms():
        if atom.name != "CA":
            continue
        res_name = atom.residue.name.strip().upper()
        aa = AA3_TO_1.get(res_name)
        if aa is None:
            continue
        out.append((aa, pos_nm[atom.index]))
    return out

def _nw_exact_pairs(seq_a, seq_b):
    n = len(seq_a)
    m = len(seq_b)
    if n == 0 or m == 0:
        return []
    match_score = 2
    mismatch_score = -1
    gap_score = -2
    dp = np.zeros((n + 1, m + 1), dtype=float)
    trace = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        dp[i, 0] = i * gap_score
        trace[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = j * gap_score
        trace[0, j] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = dp[i - 1, j - 1] + (match_score if seq_a[i - 1] == seq_b[j - 1] else mismatch_score)
            up = dp[i - 1, j] + gap_score
            left = dp[i, j - 1] + gap_score
            if diag >= up and diag >= left:
                dp[i, j] = diag
                trace[i, j] = 0
            elif up >= left:
                dp[i, j] = up
                trace[i, j] = 1
            else:
                dp[i, j] = left
                trace[i, j] = 2
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        move = trace[i, j]
        if i > 0 and j > 0 and move == 0:
            if seq_a[i - 1] == seq_b[j - 1]:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs

def _align_point_by_ordered_sequence_ca(source_topology, source_positions, target_topology, target_positions, point):
    source_ca = _ordered_standard_ca(source_topology, source_positions)
    target_ca = _ordered_standard_ca(target_topology, target_positions)
    if len(source_ca) < 3 or len(target_ca) < 3:
        return None, 0
    seq_a = "".join(item[0] for item in source_ca)
    seq_b = "".join(item[0] for item in target_ca)
    pairs = _nw_exact_pairs(seq_a, seq_b)
    if len(pairs) < 3:
        n = min(len(source_ca), len(target_ca))
        pairs = [(i, i) for i in range(n)]
    if len(pairs) < 3:
        return None, 0
    P = np.array([source_ca[i][1] for i, _ in pairs], dtype=float)
    Q = np.array([target_ca[j][1] for _, j in pairs], dtype=float)
    R, t = _kabsch_align(P, Q)
    return (point @ R.T) + t, len(pairs)

def _protein_heavy_atom_indices(topology):
    out = []
    for atom in topology.atoms():
        if not _is_dna_residue(atom.residue.name) and _atom_element(atom) != "H":
            out.append(atom.index)
    return out

def _indices_near_center(topology, positions, center, radius_nm=1.4, min_atoms=25):
    pos_nm = np.array(positions.value_in_unit(unit.nanometers))
    protein_indices = _protein_heavy_atom_indices(topology)
    if center is None or not protein_indices:
        return protein_indices
    for radius in [radius_nm, radius_nm * 1.5, radius_nm * 2.0, radius_nm * 3.0]:
        selected = []
        r2 = radius * radius
        for idx in protein_indices:
            delta = pos_nm[idx] - center
            if float(np.dot(delta, delta)) <= r2:
                selected.append(idx)
        if len(selected) >= min_atoms:
            return selected
    return protein_indices

def _infer_electropositive_site_center(topology, positions):
    """
    Fallback for receptor-only runs: pick a surface-exposed cationic/polar patch.
    This is not a substitute for a known binding site, but is much better than
    steering DNA toward the whole-protein centroid.
    """
    atoms = list(topology.atoms())
    pos_nm = np.array(positions.value_in_unit(unit.nanometers))
    protein_indices = _protein_heavy_atom_indices(topology)
    if not protein_indices:
        return None, {"source": "none", "positive_patch_atoms": 0}

    protein_pos = pos_nm[protein_indices]
    protein_center = protein_pos.mean(axis=0)
    radii = np.linalg.norm(protein_pos - protein_center[None, :], axis=1)
    surface_cutoff = float(np.percentile(radii, 55.0))

    positive_res = {"LYS", "ARG", "HIS", "HIP", "HID", "HIE"}
    negative_res = {"ASP", "GLU"}
    scored = []
    for local_i, atom_idx in enumerate(protein_indices):
        atom = atoms[atom_idx]
        res_name = atom.residue.name.strip().upper()
        atom_name = atom.name.strip().upper()
        element = _atom_element(atom)
        score = 0.0
        if res_name in positive_res and element == "N":
            score += 3.0
        elif res_name in positive_res:
            score += 1.2
        if element in {"N", "O", "S"}:
            score += 0.35
        if res_name in negative_res and element == "O":
            score -= 1.2
        if radii[local_i] < surface_cutoff:
            score *= 0.45
        if atom_name in {"NZ", "NH1", "NH2", "NE", "ND1", "NE2"}:
            score += 1.0
        if score > 0.1:
            scored.append((atom_idx, score))

    if not scored:
        return protein_center, {"source": "protein_center", "positive_patch_atoms": 0}

    coords = np.array([pos_nm[idx] for idx, _ in scored], dtype=float)
    scores = np.array([score for _, score in scored], dtype=float)
    diff = coords[:, None, :] - coords[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    density = (scores[None, :] * np.exp(-dist2 / (2.0 * 0.8 * 0.8))).sum(axis=1)
    best = int(np.argmax(density))
    patch_mask = np.sqrt(dist2[best]) <= 1.25
    patch_coords = coords[patch_mask]
    patch_scores = scores[patch_mask]
    center = np.average(patch_coords, axis=0, weights=patch_scores)
    return center, {
        "source": "electropositive_patch",
        "positive_patch_atoms": int(patch_mask.sum()),
        "patch_density": round(float(density[best]), 4),
    }

def _analyze_interface_contacts(topology, positions, contact_cutoff_nm=0.45, hbond_cutoff_nm=0.35):
    """
    Count protein-DNA close contacts and potential hydrogen bonds from final coordinates.
    H-bonds are geometry-lite heavy atom contacts: N/O/S pairs within hbond_cutoff_nm.
    """
    atoms = list(topology.atoms())
    pos_nm = np.array(positions.value_in_unit(unit.nanometers))

    protein_indices = []
    dna_indices = []
    for atom in atoms:
        element = _atom_element(atom)
        if element == "H":
            continue
        if _is_dna_residue(atom.residue.name):
            dna_indices.append(atom.index)
        else:
            protein_indices.append(atom.index)

    if not protein_indices or not dna_indices:
        return {
            "contacts": 0,
            "hbond_count": 0,
            "contact_cutoff_angstrom": round(contact_cutoff_nm * 10.0, 2),
            "hbond_cutoff_angstrom": round(hbond_cutoff_nm * 10.0, 2),
            "min_interface_distance_angstrom": None,
            "contact_residue_pairs": [],
            "top_contact_residues": [],
        }

    prot_pos = pos_nm[protein_indices]
    dna_pos = pos_nm[dna_indices]
    diff = prot_pos[:, None, :] - dna_pos[None, :, :]
    dist_nm = np.sqrt(np.sum(diff * diff, axis=-1))
    min_dist = float(dist_nm.min())

    contact_pairs = np.argwhere(dist_nm <= contact_cutoff_nm)
    contact_residue_pairs = {}
    residue_contact_counts = {}
    hbond_pairs = set()
    hbond_elements = {"N", "O", "S"}

    for pi, di in contact_pairs:
        prot_atom = atoms[protein_indices[int(pi)]]
        dna_atom = atoms[dna_indices[int(di)]]
        d = float(dist_nm[int(pi), int(di)])
        p_key = _residue_key(prot_atom)
        d_key = _residue_key(dna_atom)
        pair_key = f"{p_key} -- {d_key}"
        contact_residue_pairs[pair_key] = min(d, contact_residue_pairs.get(pair_key, d))
        residue_contact_counts[p_key] = residue_contact_counts.get(p_key, 0) + 1

        if d <= hbond_cutoff_nm and _atom_element(prot_atom) in hbond_elements and _atom_element(dna_atom) in hbond_elements:
            hbond_pairs.add((prot_atom.index, dna_atom.index))

    sorted_pairs = sorted(contact_residue_pairs.items(), key=lambda x: x[1])
    sorted_residues = sorted(residue_contact_counts.items(), key=lambda x: x[1], reverse=True)

    return {
        "contacts": int(len(contact_pairs)),
        "hbond_count": int(len(hbond_pairs)),
        "contact_cutoff_angstrom": round(contact_cutoff_nm * 10.0, 2),
        "hbond_cutoff_angstrom": round(hbond_cutoff_nm * 10.0, 2),
        "min_interface_distance_angstrom": round(min_dist * 10.0, 2),
        "contact_residue_pairs": [
            {"pair": pair, "min_distance_angstrom": round(d * 10.0, 2)}
            for pair, d in sorted_pairs[:25]
        ],
        "top_contact_residues": [
            {"protein_residue": res, "contact_count": int(count)}
            for res, count in sorted_residues[:15]
        ],
    }

def _extract_ca_positions(topology, positions):
    ca_pos = []
    for atom in topology.atoms():
        if atom.name == "CA":
            ca_pos.append(positions[atom.index])
    if not ca_pos:
        return None
    return np.array([p.value_in_unit(unit.nanometers) for p in ca_pos])

def _kabsch_align(P, Q):
    """Return rotation R and translation t to map P -> Q (both Nx3)."""
    Pc = P.mean(axis=0)
    Qc = Q.mean(axis=0)
    P0 = P - Pc
    Q0 = Q - Qc
    H = P0.T @ Q0
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = Qc - Pc @ R.T
    return R, t

def _distance_matrix(a, b):
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return np.empty((0, 0), dtype=float)
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))

def _role_positions(topology, pos_nm, indices=None, dna=False):
    atoms = list(topology.atoms())
    allowed = set(indices) if indices is not None else None
    positive_res = {"LYS", "ARG", "HIS", "HIP", "HID", "HIE"}
    negative_res = {"ASP", "GLU"}
    all_pos = []
    polar_pos = []
    positive_pos = []
    negative_pos = []
    phosphate_pos = []

    for atom in atoms:
        if allowed is not None and atom.index not in allowed:
            continue
        element = _atom_element(atom)
        if element == "H":
            continue
        res_name = atom.residue.name.strip().upper()
        atom_name = atom.name.strip().upper()
        all_pos.append(pos_nm[atom.index])
        if element in {"N", "O", "S"}:
            polar_pos.append(pos_nm[atom.index])
        if dna:
            if element == "P" or atom_name.startswith("OP") or atom_name in {"O1P", "O2P"}:
                phosphate_pos.append(pos_nm[atom.index])
                negative_pos.append(pos_nm[atom.index])
        else:
            if res_name in positive_res and element == "N":
                positive_pos.append(pos_nm[atom.index])
            if res_name in negative_res and element == "O":
                negative_pos.append(pos_nm[atom.index])

    def arr(values):
        if not values:
            return np.empty((0, 3), dtype=float)
        return np.array(values, dtype=float)

    return {
        "all": arr(all_pos),
        "polar": arr(polar_pos),
        "positive": arr(positive_pos),
        "negative": arr(negative_pos),
        "phosphate": arr(phosphate_pos),
    }

def _ligand_anchor_centers(ligand_topology, ligand_pos_nm, sequence, max_anchors=5):
    residues = list(ligand_topology.residues())
    if not residues:
        return [{"label": "ligand_center", "center": ligand_pos_nm.mean(axis=0)}]

    base_weight = {"G": 1.0, "T": 0.75, "U": 0.75, "C": 0.55, "A": 0.45}
    seq = str(sequence).upper()
    n_res = len(residues)
    scores = np.array([base_weight.get(seq[i], 0.45) if i < len(seq) else 0.45 for i in range(n_res)], dtype=float)
    window = min(5, max(1, n_res))
    window_scores = []
    for idx in range(n_res):
        lo = max(0, idx - window // 2)
        hi = min(n_res, lo + window)
        lo = max(0, hi - window)
        centrality = 1.0 - abs(idx - (n_res - 1) / 2.0) / max(1.0, n_res)
        window_scores.append((float(scores[lo:hi].sum() + 0.2 * centrality), idx, lo, hi))
    window_scores.sort(reverse=True)

    anchors = []
    used = set()
    for _, idx, lo, hi in window_scores:
        if any(abs(idx - taken) < max(2, window // 2) for taken in used):
            continue
        atom_indices = []
        for residue in residues[lo:hi]:
            for atom in residue.atoms():
                if _atom_element(atom) != "H":
                    atom_indices.append(atom.index)
        if atom_indices:
            anchors.append({
                "label": f"residues_{lo + 1}_{hi}",
                "center": ligand_pos_nm[atom_indices].mean(axis=0),
                "atom_indices": atom_indices,
            })
            used.add(idx)
        if len(anchors) >= max_anchors:
            break

    anchors.append({
        "label": "ligand_center",
        "center": ligand_pos_nm.mean(axis=0),
        "atom_indices": [atom.index for atom in ligand_topology.atoms() if _atom_element(atom) != "H"],
    })
    return anchors

def _score_candidate_pose(protein_roles, ligand_roles, ligand_pos_nm, site_center):
    d_all = _distance_matrix(protein_roles["all"], ligand_roles["all"])
    min_d = float(d_all.min()) if d_all.size else 999.0
    contact_count = int(np.count_nonzero((d_all >= 0.25) & (d_all <= 0.48))) if d_all.size else 0
    severe_clashes = int(np.count_nonzero(d_all < 0.16)) if d_all.size else 0
    soft_clash = float(np.square(np.clip(0.23 - d_all, 0.0, None)).sum()) if d_all.size else 0.0

    d_hbond = _distance_matrix(protein_roles["polar"], ligand_roles["polar"])
    hbond_like = int(np.count_nonzero((d_hbond >= 0.24) & (d_hbond <= 0.36))) if d_hbond.size else 0

    dna_negative = ligand_roles["phosphate"]
    if len(dna_negative) == 0:
        dna_negative = ligand_roles["negative"]
    d_attr = _distance_matrix(protein_roles["positive"], dna_negative)
    electro_attr = float(np.exp(-np.square((d_attr - 0.36) / 0.24)).sum()) if d_attr.size else 0.0
    d_rep = _distance_matrix(protein_roles["negative"], dna_negative)
    electro_rep = float(np.exp(-np.square((d_rep - 0.38) / 0.25)).sum()) if d_rep.size else 0.0

    if site_center is not None and len(ligand_roles["all"]):
        site_dist = float(np.linalg.norm(ligand_roles["all"] - site_center[None, :], axis=1).min())
    else:
        site_dist = None

    contact_term = min(contact_count, 80) * 0.16
    hbond_term = min(hbond_like, 24) * 0.55
    attraction_term = min(electro_attr, 30.0) * 0.55
    repulsion_term = min(electro_rep, 25.0) * 0.65
    clash_penalty = severe_clashes * 22.0 + soft_clash * 600.0
    gap_penalty = max(0.0, min_d - 0.55) * 12.0 + max(0.0, 0.22 - min_d) * 24.0
    site_penalty = abs(site_dist - 0.34) * 1.5 if site_dist is not None else 0.0

    score = contact_term + hbond_term + attraction_term - repulsion_term - clash_penalty - gap_penalty - site_penalty
    return score, {
        "min_distance_nm": round(min_d, 4),
        "contacts": contact_count,
        "hbond_like": hbond_like,
        "electrostatic_attraction": round(electro_attr, 4),
        "electrostatic_repulsion": round(electro_rep, 4),
        "severe_clashes": severe_clashes,
        "site_min_distance_nm": round(site_dist, 4) if site_dist is not None else None,
    }

def _unit_vector(vec, fallback=None):
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        return vec / norm
    if fallback is not None:
        return _unit_vector(np.array(fallback, dtype=float))
    return np.array([1.0, 0.0, 0.0], dtype=float)

def _prescreen_ligand_pose(receptor_topology, receptor_positions, ligand_topology, ligand_positions, sequence, site_center, rng, num_candidates=96):
    rec_pos_nm = np.array(receptor_positions.value_in_unit(unit.nanometers))
    lig_pos_nm = np.array(ligand_positions.value_in_unit(unit.nanometers))
    target_indices = _indices_near_center(receptor_topology, receptor_positions, site_center, radius_nm=2.4, min_atoms=120)
    protein_roles = _role_positions(receptor_topology, rec_pos_nm, indices=target_indices, dna=False)
    anchors = _ligand_anchor_centers(ligand_topology, lig_pos_nm, sequence, max_anchors=5)

    protein_indices = _protein_heavy_atom_indices(receptor_topology)
    protein_center = rec_pos_nm[protein_indices].mean(axis=0) if protein_indices else rec_pos_nm.mean(axis=0)
    normal = _unit_vector(np.array(site_center, dtype=float) - protein_center)
    gaps = [0.30, 0.38, 0.48, 0.62]

    best_pos = None
    best_score = -float("inf")
    best_details = {}
    total = max(8, int(num_candidates))

    for candidate_idx in range(total):
        anchor = anchors[candidate_idx % len(anchors)]
        if candidate_idx == 0:
            direction = normal
        else:
            jitter = rng.normal(size=3)
            direction = _unit_vector(normal + 0.55 * jitter, fallback=normal)
        gap = gaps[(candidate_idx // max(1, len(anchors))) % len(gaps)]
        rot = _random_rotation_matrix(rng)
        candidate_pos = (lig_pos_nm - anchor["center"][None, :]) @ rot.T + site_center[None, :] + direction[None, :] * gap
        ligand_roles = _role_positions(ligand_topology, candidate_pos, dna=True)
        score, details = _score_candidate_pose(protein_roles, ligand_roles, candidate_pos, site_center)
        if score > best_score:
            best_score = float(score)
            best_pos = candidate_pos
            best_details = details
            best_details.update({
                "pose_score": round(float(score), 4),
                "pose_candidates": total,
                "anchor": anchor["label"],
                "anchor_atom_indices": [int(i) for i in anchor.get("atom_indices", [])],
                "anchor_atom_count": int(len(anchor.get("atom_indices", []))),
                "target_protein_atoms": int(len(target_indices)),
            })

    if best_pos is None:
        best_pos = lig_pos_nm
        best_details = {"pose_score": 0.0, "pose_candidates": 0, "anchor": "fallback"}
    return best_pos, best_details, target_indices

def _run_md_with_time_budget(simulation, requested_steps, chunk_steps, started_at, budget_seconds, label):
    completed = 0
    requested_steps = max(0, int(requested_steps))
    chunk_steps = max(1, int(chunk_steps))
    while completed < requested_steps:
        elapsed = time.monotonic() - started_at
        if budget_seconds is not None and elapsed >= float(budget_seconds):
            print(f"  [TIME_BUDGET] Stopping {label} after {completed}/{requested_steps} steps ({elapsed:.1f}s elapsed).")
            break
        step_now = min(chunk_steps, requested_steps - completed)
        simulation.step(step_now)
        completed += step_now
    return completed

def _sequence_biophysics(sequence):
    seq = str(sequence).upper()
    length = len(seq)
    if length == 0:
        return {"length": 0, "gc_fraction": 0.0, "g_fraction": 0.0, "longest_g_run": 0}
    gc = sum(1 for b in seq if b in {"G", "C"}) / length
    g_frac = seq.count("G") / length
    longest_g_run = max((len(m.group(0)) for m in re.finditer(r"G+", seq)), default=0)
    ambiguous = sum(1 for b in seq if b not in {"A", "C", "G", "T", "U"})
    return {
        "length": int(length),
        "gc_fraction": round(float(gc), 4),
        "g_fraction": round(float(g_frac), 4),
        "longest_g_run": int(longest_g_run),
        "ambiguous_bases": int(ambiguous),
    }

def _stability_summary(delta_g, contacts, hbond_count, pose_score, site_min_distance_angstrom, truncated):
    energy_score = _sigmoid((-float(delta_g) - 5.0) / 12.0)
    contact_score = 1.0 - math.exp(-max(0, int(contacts)) / 45.0)
    hbond_score = 1.0 - math.exp(-max(0, int(hbond_count)) / 8.0)
    pose_score_norm = _sigmoid((float(pose_score) - 4.0) / 8.0)
    if site_min_distance_angstrom is None:
        retention_score = 0.55
    else:
        retention_score = math.exp(-max(0.0, float(site_min_distance_angstrom) - 5.0) / 4.0)
    score = (
        0.34 * energy_score
        + 0.24 * contact_score
        + 0.18 * hbond_score
        + 0.14 * pose_score_norm
        + 0.10 * retention_score
    )
    if truncated:
        score *= 0.92
    if score >= 0.72 and not truncated:
        confidence = "high"
    elif score >= 0.45:
        confidence = "medium"
    else:
        confidence = "low"
    return round(_clip01(score), 4), confidence

def generate_dna_amber_standard(sequence, output_path):
    """
    Generates a PDB with standard atom names (DA, DC, DG, DT).
    """
    print(f"  -> Generating AMBER-ready PDB for {len(sequence)}nt...")
    rise, twist, radius = 0.338, 36.0, 0.9 # nm
    
    import random
    valid_bases = ['A', 'C', 'G', 'T']

    with open(output_path, 'w') as f:
        atom_idx = 1
        for i, original_base in enumerate(sequence):
            # Handle Ambiguity (e.g. 'N')
            base = original_base.upper()
            if base not in valid_bases:
                new_base = random.choice(valid_bases)
                print(f"    [WARNING] Ambiguous base '{original_base}' at pos {i+1} replaced by '{new_base}' for structural modeling.")
                base = new_base

            # Termini naming: Amber requires separate templates for ends
            # 5' end: DA5, DC5... (No P)
            # 3' end: DA3, DC3... (Has P, no O3'-P bond to next)
            # Internal: DA, DC... (Has P)
            
            if i == 0:
                res_name = f"D{base}5"
            elif i == len(sequence) - 1:
                res_name = f"D{base}3"
            else:
                res_name = f"D{base}"
            
            res_seq = i + 1
            angle = math.radians(i * twist)
            z = i * rise
            
            def w(name, element, r_off, ang_off, z_off):
                nonlocal atom_idx
                ang = angle + math.radians(ang_off)
                rr = radius + r_off
                x, y = rr * math.cos(ang), rr * math.sin(ang)
                zz = z + z_off
                f.write(f"ATOM  {atom_idx:5d}  {name:<3} {res_name:<3} L{res_seq:4d}    {x*10:8.3f}{y*10:8.3f}{zz*10:8.3f}  1.00 20.00           {element}  \n")
                atom_idx += 1

            # Phosphorus (Not on 5' residue)
            if i > 0:
                w("P", "P", 0.12, -15, -0.16)
                w("OP1", "O", 0.18, -20, -0.16)
                w("OP2", "O", 0.06, -10, -0.16)
            
            w("O5'", "O", 0.05, 0, -0.10)
            w("C5'", "C", 0.00, 0, -0.05)
            w("C4'", "C", -0.10, 5, 0.0)
            w("O4'", "O", -0.20, 10, 0.0)
            w("C3'", "C", -0.10, 5, 0.1)
            w("O3'", "O", 0.05, 0, 0.16)
            w("C2'", "C", -0.20, 15, 0.1)
            w("C1'", "C", -0.25, 15, 0.0)
            
            b_atom = "N9" if base in ['A', 'G'] else "N1"
            w(b_atom, "N", -0.40, 20, 0.0)
    return output_path

def run_fast_guided_docking(
    receptor_cif,
    sequence,
    output_dir,
    tether_mode='none',
    sim_steps=250000,
    salt_molar=0.15,
    site_complex=None,
    residue_keys=None,
    time_budget_seconds=260.0,
    pose_candidates=96,
):
    started_at = time.monotonic()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[Step 3] Running FAST Guided Docking (Implicit Solvent)...")
    print(f"  -> Tether Mode: {tether_mode.upper()}")
    print(f"  -> Time budget: {float(time_budget_seconds):.1f}s")
    # Log original sequence and handle ambiguous bases deterministically
    print(f"  -> Sequence: {sequence}")
    
    # ... (Receptor/Ligand Prep Code remains same until System Creation)
    
    def _write_error_log(path, err, stage):
        try:
            with open(path, 'w') as ef:
                ef.write(f"stage={stage}\n")
                ef.write(str(err))
        except Exception:
            pass

    # 0. Clean Receptor
    clean_receptor = output_dir / "receptor_fixed.pdb"
    # Always fix receptor to avoid stale topology issues
    print(f"  -> Fixing Receptor...")
    try:
        fixer = PDBFixer(filename=str(receptor_cif))
        fixer.findMissingResidues()
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.removeHeterogens(keepWater=False)
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.0)
    except Exception as e:
        _write_error_log(output_dir / "error.log", e, "receptor_fix")
        raise
    # Resolve disulfides by adding SG-SG bonds (distance-based), then normalize residue names
    try:
        modeller_fix = app.Modeller(fixer.topology, fixer.positions)
        cys_sg = []
        for res in modeller_fix.topology.residues():
            if res.name in ["CYS", "CYM", "CYX"]:
                sg = None
                for atom in res.atoms():
                    if atom.name == "SG":
                        sg = atom
                        break
                if sg is not None:
                    cys_sg.append((res, sg))
        # detect disulfides by SG-SG distance < 0.25 nm
        positions = modeller_fix.positions
        disulfide_pairs = []
        for i in range(len(cys_sg)):
            res_i, atom_i = cys_sg[i]
            for j in range(i + 1, len(cys_sg)):
                res_j, atom_j = cys_sg[j]
                dist = unit.norm(positions[atom_i.index] - positions[atom_j.index])
                if dist < 0.25 * unit.nanometers:
                    modeller_fix.topology.addBond(atom_i, atom_j)
                    disulfide_pairs.append((res_i, res_j))
        disulfide_res = {r for pair in disulfide_pairs for r in pair}
        for res in modeller_fix.topology.residues():
            if res.name in ["CYS", "CYM", "CYX"]:
                res.name = "CYX" if res in disulfide_res else "CYS"
        if disulfide_pairs:
            print(f"  -> Disulfide bonds detected: {len(disulfide_pairs)}")
        fixer_top = modeller_fix.topology
        fixer_pos = modeller_fix.positions
    except Exception as e:
        print(f"  [WARNING] Disulfide handling failed: {e}")
        fixer_top = fixer.topology
        fixer_pos = fixer.positions
    with open(clean_receptor, 'w') as f:
        app.PDBFile.writeFile(fixer_top, fixer_pos, f)

    # 1. Ligand Prep
    lig_raw = output_dir / "ligand_raw.pdb"
    try:
        generate_dna_amber_standard(sequence, lig_raw)
    except Exception as e:
        _write_error_log(output_dir / "error.log", e, "ligand_generate")
        raise
    
    try:
        fixer = PDBFixer(filename=str(lig_raw))
        fixer.findMissingResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
    except Exception as e:
        print(f"CRITICAL ERROR processing ligand PDB: {e}")
        print("Ligand PDB Head:")
        with open(lig_raw, 'r') as f:
            print(f.read(500))
        _write_error_log(output_dir / "error.log", e, "ligand_fix")
        raise e
    fixer.addMissingHydrogens(7.0)
    lig_fixed = output_dir / "ligand_fixed.pdb"
    with open(lig_fixed, 'w') as f:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, f)

    # 2. Setup System
    forcefield = app.ForceField('amber14-all.xml', 'implicit/obc2.xml')
    rec_topology = fixer_top
    rec_positions = fixer_pos
    pdb_lig = app.PDBFile(str(lig_fixed))
    modeller = app.Modeller(rec_topology, rec_positions)
    
    # Optional: site-guided placement
    binding_res_set = set()
    site_center = None
    site_source = "none"
    site_metadata = {}
    if residue_keys:
        manual_center, manual_labels = _site_center_from_residue_keys(rec_topology, rec_positions, residue_keys)
        if manual_center is not None:
            site_center = manual_center
            site_source = "manual_residue_keys"
            site_metadata["manual_residues_mapped"] = manual_labels
            print(f"  -> Manual binding site residues mapped: {len(manual_labels)}")
    if site_complex:
        try:
            c_top, c_pos = _load_structure(site_complex)
            binding_res_set, site_center = _find_binding_site_residues(c_top, c_pos, cutoff_nm=0.8)
            if binding_res_set:
                print(f"  -> Binding site residues from complex: {len(binding_res_set)}")
                mapped_keys = ";".join(f"{chain}:{res_id}" for chain, res_id, _ in sorted(binding_res_set))
                mapped_center, mapped_labels = _site_center_from_residue_keys(rec_topology, rec_positions, mapped_keys)
                if mapped_center is not None:
                    site_center = mapped_center
                    site_source = "complex_contact_residue_mapping"
                    site_metadata["complex_residues_mapped"] = mapped_labels
                    print(f"  -> Mapped complex contact residues onto receptor: {len(mapped_labels)}")
            # Align complex protein to receptor protein to map site center when residue IDs differ.
            if site_center is not None and site_source != "complex_contact_residue_mapping":
                aligned_center, n_common = _align_point_by_common_ca(c_top, c_pos, rec_topology, rec_positions, site_center)
                if aligned_center is not None:
                    site_center = aligned_center
                    site_source = "complex_common_ca_alignment"
                    site_metadata["common_ca_atoms"] = int(n_common)
                    print(f"  -> Applied common-CA alignment for site center ({n_common} CA atoms).")
                else:
                    aligned_center, n_pairs = _align_point_by_ordered_sequence_ca(c_top, c_pos, rec_topology, rec_positions, site_center)
                    if aligned_center is not None:
                        site_center = aligned_center
                        site_source = "complex_sequence_ca_alignment"
                        site_metadata["sequence_ca_pairs"] = int(n_pairs)
                        print(f"  -> Applied sequence-order CA alignment for site center ({n_pairs} CA pairs).")
                    else:
                        site_source = "complex_unaligned"
                        print("  [WARNING] Could not align complex to receptor; using unaligned site center.")
        except Exception as e:
            print(f"  [WARNING] Failed to parse site_complex: {e}")

    # Initial Position (robust placement to avoid clashes)
    pos_rec = np.array(rec_positions.value_in_unit(unit.nanometers))
    lig_pos = np.array(pdb_lig.positions.value_in_unit(unit.nanometers))
    if site_center is None:
        site_center, inferred_meta = _infer_electropositive_site_center(rec_topology, rec_positions)
        site_source = inferred_meta.get("source", "electropositive_patch")
        site_metadata.update(inferred_meta)
        if site_center is not None:
            print(f"  -> Inferred receptor-only DNA-binding patch: {site_source}")
    seed = _stable_seed(f"{sequence}|{Path(str(receptor_cif)).name}|{site_source}")
    rng = np.random.default_rng(seed)
    placement_stats = {}
    if site_center is not None:
        best_pos, placement_stats, target_protein_indices = _prescreen_ligand_pose(
            rec_topology,
            rec_positions,
            pdb_lig.topology,
            pdb_lig.positions,
            sequence,
            site_center,
            rng,
            num_candidates=pose_candidates,
        )
        print(f"  -> Pose pre-screen score: {placement_stats.get('pose_score', 0.0):.3f}")
        print(f"  -> Ligand placement min distance: {placement_stats.get('min_distance_nm', 0.0):.3f} nm")
    else:
        best_pos, best_min = _place_ligand_away(pos_rec, lig_pos, rng, offset_nm=2.5, min_dist_nm=0.22)
        target_protein_indices = list(range(0, rec_topology.getNumAtoms()))
        placement_stats = {
            "pose_score": 0.0,
            "pose_candidates": 1,
            "min_distance_nm": round(best_min, 4),
            "anchor": "fallback_random",
        }
        print(f"  -> Ligand placement min distance: {best_min:.3f} nm")
    modeller.add(pdb_lig.topology, best_pos * unit.nanometers)
    
    # FIX: AMBER needs DA5/DC5 for 5' and DA3/DC3 for 3'.
    # We must ensure this is strictly enforced in the topology.
    print("  -> Enforcing AMBER-compliant residue names for DNA...")
    standard_map = {'A': 'DA', 'C': 'DC', 'G': 'DG', 'T': 'DT', 'U': 'DU'}
    for chain in modeller.topology.chains():
        residues = list(chain.residues())
        if len(residues) > 0:
            # Check if it's a DNA chain
            res_names = [r.name.strip().upper() for r in residues]
            is_dna = any(name in ['DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'U'] for name in res_names)
            
            if is_dna:
                for i, res in enumerate(residues):
                    # Strip existing suffix if any
                    base = res.name.strip().upper()
                    for k in ['5', '3']: 
                        if base.endswith(k): base = base[:-1]
                    if base in standard_map: base = standard_map[base]
                    
                    if i == 0: res.name = f"{base}5"
                    elif i == len(residues) - 1: res.name = f"{base}3"
                    else: res.name = base
                print(f"     Processed DNA chain with {len(residues)} residues.")
                
    def create_system_resolved(topology, positions, forcefield, **kwargs):
        residue_templates = {}
        local_kwargs = dict(kwargs)
        for _ in range(20):
            try:
                return forcefield.createSystem(topology, residueTemplates=residue_templates, **local_kwargs)
            except Exception as e:
                msg = str(e)
                if "implicitSolventSaltConc" in msg and "never used" in msg:
                    # Older OpenMM builds may reject this kwarg for some models; retry without it
                    local_kwargs.pop("implicitSolventSaltConc", None)
                    continue
                m = re.search(r"Multiple non-identical matching templates found for residue (\d+) \(([^)]+)\): (.+)\.", msg)
                if m:
                    res_index = int(m.group(1))
                    res_name = m.group(2)
                    templates = [t.strip() for t in m.group(3).split(",")]
                    # pick template matching residue name if possible, else first
                    chosen = res_name if res_name in templates else templates[0]
                    # find residue by index
                    res_obj = None
                    for res in topology.residues():
                        if getattr(res, "index", None) == res_index:
                            res_obj = res
                            break
                    if res_obj is None:
                        for i, res in enumerate(topology.residues()):
                            if i == res_index:
                                res_obj = res
                                break
                    if res_obj is None:
                        raise
                    residue_templates[res_obj] = chosen
                    continue
                raise
        raise RuntimeError("Failed to resolve residue templates after multiple attempts.")

    try:
        system = create_system_resolved(
            modeller.topology,
            modeller.positions,
            forcefield,
            nonbondedMethod=app.CutoffNonPeriodic,
            nonbondedCutoff=2.0*unit.nanometers,
            constraints=app.HBonds,
            implicitSolventSaltConc=salt_molar*unit.molar,
            ignoreExternalBonds=True
        )
    except Exception as e:
        _write_error_log(output_dir / "error.log", e, "system_create")
        raise
    
    # --- SPR TETHERING LOGIC ---
    if tether_mode in ['5prime', '3prime']:
        print(f"  -> Applying SPR Tether to {tether_mode}...")
        # Find the DNA chain by residue names (more robust than hardcoded chain index)
        dna_residue_names = {'DA', 'DC', 'DG', 'DT', 'DA5', 'DC5', 'DG5', 'DT5', 'DA3', 'DC3', 'DG3', 'DT3'}
        ligand_chain = None
        for chain in modeller.topology.chains():
            res_names = {r.name for r in chain.residues()}
            if res_names & dna_residue_names:  # Intersection exists
                ligand_chain = chain
                break
        
        if ligand_chain is None:
            print("  [WARNING] Could not find DNA chain for tethering, skipping SPR tether.")
        else:
            ligand_residues = list(ligand_chain.residues())
        
            if tether_mode == '5prime':
                target_res = ligand_residues[0]
                desc = "5' End"
            else:
                target_res = ligand_residues[-1]
                desc = "3' End"
                
            # Tether the C5' or C3' atom, or Phosphorus
            tether_indices = []
            for atom in target_res.atoms():
                # Backbone heavy atoms are good anchors
                if atom.name in ["P", "O5'", "C5'", "C3'", "O3'"]:
                    tether_indices.append(atom.index)
            
            if not tether_indices:
                # Fallback: tether first atom
                tether_indices.append(list(target_res.atoms())[0].index)
                
            # Harmonic Restraint: k * (r - r0)^2
            # We tether it to its INITIAL position
            tether_force = mm.CustomExternalForce("k * ((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
            tether_force.addGlobalParameter("k", 1000.0)  # Strong bond
            tether_force.addPerParticleParameter("x0")
            tether_force.addPerParticleParameter("y0")
            tether_force.addPerParticleParameter("z0")
            
            # Current positions
            all_pos = modeller.positions.value_in_unit(unit.nanometers)
            
            for idx in tether_indices:
                pos = all_pos[idx]
                tether_force.addParticle(idx, [pos[0], pos[1], pos[2]])
                
            system.addForce(tether_force)
            print(f"     Tethered {len(tether_indices)} atoms at {desc}")
    
    # 3. Steering Force
    print("  -> Adding Steering Force...")
    # Use atom counts from original PDBs (before merge) to identify indices
    # Use the same site-focused atom set selected by pose pre-screening.
    if target_protein_indices:
        protein_indices = list(target_protein_indices)
    else:
        protein_indices = list(range(0, rec_topology.getNumAtoms()))

    n_protein_atoms = rec_topology.getNumAtoms()
    n_ligand_atoms = pdb_lig.topology.getNumAtoms()
    receptor_all_indices = list(range(n_protein_atoms))
    ligand_indices = list(range(n_protein_atoms, n_protein_atoms + n_ligand_atoms))
    anchor_local_indices = [
        int(i) for i in placement_stats.get("anchor_atom_indices", [])
        if 0 <= int(i) < n_ligand_atoms
    ]
    ligand_steering_indices = [n_protein_atoms + i for i in anchor_local_indices]
    if len(ligand_steering_indices) < 3:
        ligand_steering_indices = ligand_indices
    print(f"     Protein indices: 0-{n_protein_atoms-1} ({n_protein_atoms} atoms)")
    print(f"     Ligand indices: {n_protein_atoms}-{n_protein_atoms + n_ligand_atoms - 1} ({n_ligand_atoms} atoms)")
    print(f"     Ligand steering atoms: {len(ligand_steering_indices)}")
            
    steering = mm.CustomCentroidBondForce(2, "0.5 * k * (distance(g1, g2) - r0)^2")
    steering.addPerBondParameter("k")
    steering.addPerBondParameter("r0")
    g1 = steering.addGroup(protein_indices)
    g2 = steering.addGroup(ligand_steering_indices)
    # Start with k=0 (No steering during folding)
    steering.addBond([g1, g2], [0.0, 0.0])
    system.addForce(steering)

    # Optional: site restraint to keep ligand near binding site
    site_force = None
    if site_center is not None:
        print("  -> Adding Site Restraint Force...")
        # Restrain the selected ligand binding window, not the whole aptamer centroid.
        site_force = mm.CustomCentroidBondForce(2, "0.5 * k * (distance(g1, g2) - r0)^2")
        site_force.addPerBondParameter("k")
        site_force.addPerBondParameter("r0")
        sg1 = site_force.addGroup(protein_indices)
        sg2 = site_force.addGroup(ligand_steering_indices)
        site_force.addBond([sg1, sg2], [35.0, 0.42])
        system.addForce(site_force)

    # 4. Simulation
    platform_order = []
    try:
        mm.Platform.getPlatformByName('CUDA')
        platform_order = ['CUDA', 'CPU']
    except Exception:
        platform_order = ['CPU']

    simulation = None
    for attempt, plat_name in enumerate(platform_order):
        try:
            platform = mm.Platform.getPlatformByName(plat_name)
            props = {'Precision': 'mixed'} if plat_name == 'CUDA' else {}
            integrator = mm.LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
            simulation = app.Simulation(modeller.topology, system, integrator, platform, props)
            simulation.context.setPositions(modeller.positions)
            # 5.1 Fold (SA)
            print("  -> Phase 1: Heavy Minimization & Initial Fold...")
            # Clash-aware pose pre-screening lets us keep minimization bounded for UI use.
            simulation.minimizeEnergy(tolerance=20.0*unit.kilojoules_per_mole/unit.nanometer, maxIterations=1800)
            break
        except Exception as e:
            print(f"  [WARNING] Minimization failed on {plat_name}: {e}")
            if attempt == len(platform_order) - 1:
                _write_error_log(output_dir / "error.log", e, "minimize")
                raise
            simulation = None

    actual_md_steps = 0
    # Slow temperature ramp to prevent "explosions"
    for temp in [100, 200, 300]:
        integrator.setTemperature(temp*unit.kelvin)
        actual_md_steps += _run_md_with_time_budget(
            simulation,
            requested_steps=700,
            chunk_steps=350,
            started_at=started_at,
            budget_seconds=time_budget_seconds,
            label=f"temperature ramp {temp}K",
        )
    
    # 5.2 Dock
    print("  -> Phase 2: Guided Docking (Steering to Surface)...")
    dock_r0 = 0.45 if site_center is not None else 2.0
    dock_k = 18.0 if site_center is not None else 20.0
    steering.setBondParameters(0, [g1, g2], [dock_k, dock_r0])
    steering.updateParametersInContext(simulation.context)
    if site_force is not None:
        site_force.setBondParameters(0, [sg1, sg2], [35.0, 0.42])
        site_force.updateParametersInContext(simulation.context)
    dock_requested = min(18000, max(4000, int(sim_steps) // 5))
    try:
        actual_md_steps += _run_md_with_time_budget(
            simulation,
            requested_steps=dock_requested,
            chunk_steps=1000,
            started_at=started_at,
            budget_seconds=time_budget_seconds,
            label="guided docking",
        )
    except Exception as e:
        _write_error_log(output_dir / "error.log", e, "dock_step")
        raise
    
    # 5.3 Equilibrium
    print("  -> Phase 3: Free Equilibrium...")
    # Turn off steering: k=0, r0=2.0
    steering.setBondParameters(0, [g1, g2], [0.0, 2.0])
    steering.updateParametersInContext(simulation.context)
    if site_force is not None:
        # Keep a light restraint on the selected binding window so the quick
        # relaxation remains a local stability test rather than a blind search.
        site_force.setBondParameters(0, [sg1, sg2], [6.0, 0.45])
        site_force.updateParametersInContext(simulation.context)
    # Note: Tether Force stays active if added!
    
    out_pdb = output_dir / 'complex_md_final.pdb'
    simulation.reporters.append(app.PDBReporter(str(out_pdb), 1000))
    try:
        actual_md_steps += _run_md_with_time_budget(
            simulation,
            requested_steps=sim_steps,
            chunk_steps=1000,
            started_at=started_at,
            budget_seconds=time_budget_seconds,
            label="free equilibrium",
        )
    except Exception as e:
        _write_error_log(output_dir / "error.log", e, "equilibrium")
        raise
    print(f"Equilibrium Done. Saved to: {out_pdb}")

    # --- MM/GBSA CALCULATION (Correct Single Trajectory Method) ---
    print("  -> Phase 4: Calculating MM/GBSA Binding Energy...")
    print("     Using Single Trajectory approach with identical coordinates...")
    try:
        # Step 1: Get final frame from complex simulation. Rebuild a clean
        # physical system for energy so steering/site/tether restraints do not
        # contaminate the MM/GBSA proxy.
        final_state = simulation.context.getState(getPositions=True)
        all_positions = final_state.getPositions(asNumpy=True)  # Get as numpy array with units
        
        # Verify atom counts
        n_protein = len(receptor_all_indices)
        n_ligand = len(ligand_indices)
        n_total = len(list(modeller.topology.atoms()))
        print(f"     Total atoms: {n_total}, Protein: {n_protein}, Ligand: {n_ligand}")
        
        # Use CPU platform to avoid CUDA resource conflicts
        cpu_platform = mm.Platform.getPlatformByName('CPU')

        # Step 2a: Clean complex energy
        complex_system = create_system_resolved(
            modeller.topology,
            all_positions,
            forcefield,
            nonbondedMethod=app.CutoffNonPeriodic,
            nonbondedCutoff=2.0*unit.nanometers,
            constraints=app.HBonds,
            implicitSolventSaltConc=salt_molar*unit.molar,
            ignoreExternalBonds=True
        )
        complex_integrator = mm.LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
        complex_sim = app.Simulation(modeller.topology, complex_system, complex_integrator, cpu_platform)
        complex_sim.context.setPositions(all_positions)
        e_complex = complex_sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        del complex_sim
        
        # Step 2b: Receptor Energy
        # Extract protein positions from the full array
        rec_pos_array = all_positions[receptor_all_indices]  # NumPy slicing preserves units
        rec_system = create_system_resolved(
            rec_topology,
            rec_pos_array,
            forcefield,
            nonbondedMethod=app.CutoffNonPeriodic,
            nonbondedCutoff=2.0*unit.nanometers,
            constraints=app.HBonds,
            implicitSolventSaltConc=salt_molar*unit.molar,
            ignoreExternalBonds=True
        )
        rec_integrator = mm.LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
        rec_sim = app.Simulation(rec_topology, rec_system, rec_integrator, cpu_platform)
        rec_sim.context.setPositions(rec_pos_array)
        e_receptor = rec_sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        del rec_sim
        
        # Step 2c: Ligand Energy
        lig_pos_array = all_positions[ligand_indices]  # NumPy slicing preserves units
        lig_system = create_system_resolved(
            pdb_lig.topology,
            lig_pos_array,
            forcefield,
            nonbondedMethod=app.CutoffNonPeriodic,
            nonbondedCutoff=2.0*unit.nanometers,
            constraints=app.HBonds,
            implicitSolventSaltConc=salt_molar*unit.molar,
            ignoreExternalBonds=True
        )
        lig_integrator = mm.LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
        lig_sim = app.Simulation(pdb_lig.topology, lig_system, lig_integrator, cpu_platform)
        lig_sim.context.setPositions(lig_pos_array)
        e_ligand = lig_sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        del lig_sim
        
        # Step 3: Calculate binding free energy
        delta_g = e_complex - (e_receptor + e_ligand)
        
        print(f"     E_complex   = {e_complex:.2f} kcal/mol")
        print(f"     E_receptor  = {e_receptor:.2f} kcal/mol")
        print(f"     E_ligand    = {e_ligand:.2f} kcal/mol")
        print(f"  -> ΔG_bind     = {delta_g:.2f} kcal/mol")
        
        if delta_g > 0:
            print(f"     [INFO] Positive energy suggests unfavorable interaction")
            
    except Exception as e:
        import traceback
        print(f"  [ERROR] MM/GBSA calculation failed: {e}")
        traceback.print_exc()
        delta_g = 0.0
        e_complex, e_receptor, e_ligand = 0.0, 0.0, 0.0

    print("  -> Phase 5: Analyzing protein-DNA interface contacts...")
    final_site_min_distance_angstrom = None
    try:
        final_state = simulation.context.getState(getPositions=True)
        contact_stats = _analyze_interface_contacts(modeller.topology, final_state.getPositions())
        if site_center is not None:
            final_pos_nm = np.array(final_state.getPositions().value_in_unit(unit.nanometers))
            ligand_final = final_pos_nm[ligand_indices]
            final_site_min_distance_angstrom = round(
                float(np.linalg.norm(ligand_final - site_center[None, :], axis=1).min()) * 10.0,
                2,
            )
        print(f"     Close contacts <= {contact_stats['contact_cutoff_angstrom']:.2f} A: {contact_stats['contacts']}")
        print(f"     Potential H-bonds <= {contact_stats['hbond_cutoff_angstrom']:.2f} A: {contact_stats['hbond_count']}")
        if contact_stats.get("min_interface_distance_angstrom") is not None:
            print(f"     Min interface distance: {contact_stats['min_interface_distance_angstrom']:.2f} A")
        if final_site_min_distance_angstrom is not None:
            print(f"     Min ligand-site distance: {final_site_min_distance_angstrom:.2f} A")
    except Exception as e:
        print(f"  [WARNING] Interface contact analysis failed: {e}")
        contact_stats = {
            "contacts": 0,
            "hbond_count": 0,
            "contact_cutoff_angstrom": 4.5,
            "hbond_cutoff_angstrom": 3.5,
            "min_interface_distance_angstrom": None,
            "contact_residue_pairs": [],
            "top_contact_residues": [],
        }
    
    # Save stats to JSON
    requested_md_steps = int(2100 + dock_requested + sim_steps)
    elapsed_seconds = time.monotonic() - started_at
    truncated_by_budget = actual_md_steps < requested_md_steps
    placement_for_json = dict(placement_stats)
    placement_for_json.pop("anchor_atom_indices", None)
    stability_score, confidence = _stability_summary(
        delta_g=delta_g,
        contacts=contact_stats.get("contacts", 0),
        hbond_count=contact_stats.get("hbond_count", 0),
        pose_score=placement_stats.get("pose_score", 0.0),
        site_min_distance_angstrom=final_site_min_distance_angstrom,
        truncated=truncated_by_budget,
    )
    stats = {
        'method': 'quick_site_guided_mmgbsa_v2',
        'binding_energy_kcal': round(delta_g, 2),
        'stability_score': stability_score,
        'confidence': confidence,
        'e_complex': round(e_complex, 2),
        'e_receptor': round(e_receptor, 2),
        'e_ligand': round(e_ligand, 2),
        'requested_md_steps': requested_md_steps,
        'actual_md_steps': int(actual_md_steps),
        'truncated_by_time_budget': bool(truncated_by_budget),
        'time_budget_seconds': round(float(time_budget_seconds), 2),
        'elapsed_seconds': round(float(elapsed_seconds), 2),
        'tether_mode': tether_mode,
        'salt_molar': salt_molar,
        'site_source': site_source,
        'site_metadata': site_metadata,
        'placement': placement_for_json,
        'final_site_min_distance_angstrom': final_site_min_distance_angstrom,
        'sequence_biophysics': _sequence_biophysics(sequence),
        **contact_stats,
    }
    with open(output_dir / 'sim_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"FINAL_BINDING_ENERGY: {delta_g:.2f}")
    print(f"FINAL_STABILITY_SCORE: {stability_score:.3f} ({confidence})")
    print(f"SUCCESS! All results saved to: {output_dir}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--receptor', required=True)
    parser.add_argument('--sequence', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--tether_mode', default='none', choices=['none', '5prime', '3prime'])
    parser.add_argument('--steps', type=int, default=250000, help='Number of equilibrium simulation steps')
    parser.add_argument('--salt_molar', type=float, default=0.15, help='Implicit solvent salt concentration (M)')
    parser.add_argument('--site_complex', default=None, help='Protein-DNA complex file to define binding site (PDB/CIF)')
    parser.add_argument('--residue_keys', default=None, help='Manual receptor residues, e.g. "A:10;A:12;B:5"')
    parser.add_argument('--time_budget_seconds', type=float, default=260.0, help='Per-sample wall-clock budget for MD phases')
    parser.add_argument('--pose_candidates', type=int, default=96, help='Number of fast rigid-body poses to pre-screen')
    args = parser.parse_args()
    
    run_fast_guided_docking(
        args.receptor,
        args.sequence,
        args.output_dir,
        args.tether_mode,
        args.steps,
        args.salt_molar,
        args.site_complex,
        args.residue_keys,
        args.time_budget_seconds,
        args.pose_candidates,
    )

if __name__ == "__main__":
    main()
