
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from Bio.PDB.SASA import ShrakeRupley

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from scripts.data_prep import build_lock_feature_dataset as blfd
    from scripts.data_prep import build_finetune_site_mapping as sm
    from scripts.core.structure_loading import load_structure
except ImportError:
    import build_lock_feature_dataset as blfd
    import build_finetune_site_mapping as sm
    from structure_loading import load_structure


def _log(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(msg, flush=True)


def _merge_shard_outputs(shard_dirs: list[Path], merged_dir: Path, verbose: bool = True) -> None:
    graphs_dir = merged_dir / 'graphs'
    graphs_dir.mkdir(parents=True, exist_ok=True)

    meta_parts = []
    pos_parts = []
    err_parts = []
    total_graphs = 0
    for shard_dir in shard_dirs:
        mp = shard_dir / 'metadata.parquet'
        pp = shard_dir / 'positive_samples.parquet'
        ep = shard_dir / 'errors.csv'
        gp = shard_dir / 'graphs'
        if mp.exists():
            meta_parts.append(pd.read_parquet(mp))
        if pp.exists():
            pos_parts.append(pd.read_parquet(pp))
        if ep.exists():
            err_parts.append(pd.read_csv(ep))
        if gp.exists():
            for src in gp.glob('*.pt'):
                dst = graphs_dir / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)
                    total_graphs += 1

    meta_df = pd.concat(meta_parts, ignore_index=True) if meta_parts else pd.DataFrame()
    pos_df = pd.concat(pos_parts, ignore_index=True) if pos_parts else pd.DataFrame()
    err_df = pd.concat(err_parts, ignore_index=True) if err_parts else pd.DataFrame()
    if not meta_df.empty:
        if 'sample_id' in meta_df.columns:
            meta_df['graph_path'] = meta_df['sample_id'].map(lambda s: str((graphs_dir / f'{s}.pt').resolve()))
        meta_df = meta_df.sort_values(['is_blind_hotspot', 'branch', 'pure_protein_id', 'sample_id']).reset_index(drop=True)
    if not pos_df.empty and 'sample_id' in pos_df.columns:
        pos_df['graph_path'] = pos_df['sample_id'].map(lambda s: str((graphs_dir / f'{s}.pt').resolve()))
    meta_df.to_csv(merged_dir / 'metadata.csv', index=False, encoding='utf-8-sig')
    meta_df.to_parquet(merged_dir / 'metadata.parquet', index=False)
    pos_df.to_parquet(merged_dir / 'positive_samples.parquet', index=False)
    if not err_df.empty:
        err_df.to_csv(merged_dir / 'errors.csv', index=False, encoding='utf-8-sig')
    report = {
        'input_rows': int(sum(json.loads((d / 'processing_report.json').read_text(encoding='utf-8')).get('input_rows', 0) for d in shard_dirs if (d / 'processing_report.json').exists())),
        'output_rows': int(len(meta_df)),
        'positive_rows': int(len(pos_df)),
        'graph_files': int(len(list(graphs_dir.glob('*.pt')))),
        'error_rows': int(len(err_df)),
        'strict_physics': bool(any(json.loads((d / 'processing_report.json').read_text(encoding='utf-8')).get('strict_physics', False) for d in shard_dirs if (d / 'processing_report.json').exists())),
        'enable_hotspot': bool(any(json.loads((d / 'processing_report.json').read_text(encoding='utf-8')).get('enable_hotspot', False) for d in shard_dirs if (d / 'processing_report.json').exists())),
        'output_dir': str(merged_dir),
        'parallel_shards': int(len(shard_dirs)),
    }
    (merged_dir / 'processing_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    _log(f"[OK] merged shards={len(shard_dirs)} graphs={report['graph_files']} errors={report['error_rows']} -> {merged_dir}", verbose)


def _load_structure(path: Path):
    return load_structure(path)


def _sanitize_sample_id(text: str) -> str:
    out = []
    for ch in str(text):
        if ch.isalnum() or ch in {'_', '-'}:
            out.append(ch)
        else:
            out.append('_')
    return ''.join(out)


def _parse_residue_keys(text: str) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    if not text or str(text).lower() == 'nan':
        return out
    for item in str(text).split(';'):
        item = item.strip()
        if not item or ':' not in item:
            continue
        ch, rs = item.split(':', 1)
        ch = str(ch).strip()
        try:
            resseq = int(str(rs).strip())
        except Exception:
            continue
        if ch:
            out.add((ch, resseq))
    return out


def _stringify_residue_keys(keys: set[tuple[str, int]]) -> str:
    return ';'.join(f'{ch}:{rs}' for ch, rs in sorted(keys))


def _collect_contact_rows_for_chain(site_residues: list, dna_chain, cutoff: float = 5.0) -> list[dict[str, Any]]:
    prot_atoms = []
    for res in site_residues:
        prot_atoms.extend(list(res.get_atoms()))
    dna_res, _ = blfd._collect_residue_atoms(dna_chain, blfd._is_dna_res)
    if not prot_atoms or not dna_res:
        return []
    ns_prot_atom = blfd.NeighborSearch(prot_atoms)
    contact_rows: list[dict[str, Any]] = []
    nt_idx = 0
    for d_res in dna_res:
        nt_idx += 1
        for d_atom in d_res.get_atoms():
            d_atom_name = d_atom.get_name()
            d_atom_type = blfd._dna_atom_type(d_atom_name)
            near_atoms = ns_prot_atom.search(d_atom.coord, cutoff, level="A")
            best_by_res = {}
            for pa in near_atoms:
                p_res = pa.get_parent()
                p_chain = p_res.get_parent().id
                p_resseq = int(p_res.id[1])
                res_key = (p_chain, p_resseq)
                dd = blfd._distance(d_atom.coord, pa.coord)
                prev = best_by_res.get(res_key)
                if prev is None or dd < prev[0]:
                    best_by_res[res_key] = (dd, pa, p_res)
            for (p_chain, p_resseq), (md, pa, p_res) in best_by_res.items():
                p_name = p_res.get_resname().strip().upper()
                min_atom_name = pa.get_name()
                protein_atom_type = "backbone" if min_atom_name in blfd.PROTEIN_BACKBONE_ATOMS else "sidechain"
                hbond_like = 0
                if float(md) <= 3.5 and (p_name in blfd.DONOR_SET or p_name in blfd.ACCEPTOR_SET) and (d_atom.element in {"N", "O"}):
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
    return contact_rows


def _prepare_complex_supervision(
    complex_path: Path,
    complex_contact_keys: set[tuple[str, int]],
    dna_proximity_k: int = 12,
    target_dna_chain_id: str | None = None,
) -> dict[str, Any]:
    structure = _load_structure(complex_path)
    model = next(structure.get_models())
    aa_lookup = {}
    for ch in model.get_chains():
        for res in ch:
            if blfd._is_aa_res(res):
                aa_lookup[(str(ch.id), int(res.id[1]))] = res
    site_residues = [aa_lookup[k] for k in sorted(complex_contact_keys) if k in aa_lookup]
    if not site_residues:
        raise RuntimeError("missing_complex_site_residues")

    best = None
    for ch in model.get_chains():
        dna_res, _ = blfd._collect_residue_atoms(ch, blfd._is_dna_res)
        if not dna_res:
            continue
        if target_dna_chain_id and str(ch.id) != str(target_dna_chain_id):
            continue
        contact_rows = _collect_contact_rows_for_chain(site_residues, ch, cutoff=5.0)
        if not contact_rows:
            continue
        if best is None or len(contact_rows) > len(best["contact_rows"]):
            best = {"chain": ch, "dna_res": dna_res, "contact_rows": contact_rows}
    if best is None:
        raise RuntimeError("missing_complex_dna_contacts")

    dna_chain = best["chain"]
    dna_res = best["dna_res"]
    contact_rows = best["contact_rows"]
    dna_trace = blfd._dna_backbone_trace(dna_res)
    dna_base_centroids, dna_base_normals, dna_glyco_vecs, dna_base_valid = blfd._dna_base_orientation(dna_res)
    dna_base_onehot = blfd._dna_base_onehot(dna_res)
    dna_contact_mask = np.zeros((len(dna_res),), dtype=np.float32)
    for r in contact_rows:
        nt_idx = int(r.get("dna_nt_index", 0)) - 1
        if 0 <= nt_idx < len(dna_contact_mask):
            dna_contact_mask[nt_idx] = 1.0
    dna_prox = blfd._compute_dna_proximity_features(site_residues, dna_res, dna_proximity_k=int(dna_proximity_k))
    return {
        "dna_chain_id": str(dna_chain.id),
        "dna_seq": blfd._extract_dna_seq(dna_chain),
        "dna_trace": dna_trace.astype(np.float32),
        "dna_base_centroids": dna_base_centroids.astype(np.float32),
        "dna_base_normals": dna_base_normals.astype(np.float32),
        "dna_glyco_vecs": dna_glyco_vecs.astype(np.float32),
        "dna_base_valid": dna_base_valid.astype(np.float32),
        "dna_base_onehot": dna_base_onehot.astype(np.float32),
        "dna_contact_mask": dna_contact_mask.astype(np.float32),
        "dna_prox": dna_prox,
        "contact_rows": contact_rows,
        "dna_length_complex": int(len(dna_res)),
    }


def _cluster_site_components(
    ctx: dict[str, Any],
    site_keys: set[tuple[str, int]],
    allowed_patch_chains: set[str] | None = None,
) -> list[set[tuple[str, int]]]:
    all_residue_centers = ctx['all_residue_centers']
    lookup = ctx['lookup']
    filtered = {k for k in site_keys if k in lookup and k in all_residue_centers}
    if allowed_patch_chains is not None:
        filtered = {k for k in filtered if k[0] in allowed_patch_chains}
    if not filtered:
        return []
    surface_keys = {k for k, r in lookup.items() if float(getattr(r, 'sasa', 0.0)) > 5.0}
    if allowed_patch_chains is not None:
        surface_keys = {k for k in surface_keys if k[0] in allowed_patch_chains}
    clusters = blfd._site_clusters_3d_surface(
        contact_res_keys=filtered,
        all_residue_centers=all_residue_centers,
        surface_keys=surface_keys,
        link_cutoff=8.0,
    )
    out = []
    seen = set()
    for comp in clusters:
        comp = {k for k in comp if k in filtered}
        if not comp:
            continue
        sig = tuple(sorted(comp))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(comp)
    if not out:
        out = [filtered]
    return out


def _build_complex_surface_context(model, protein_chain_filter: set[str] | None = None) -> dict[str, Any]:
    sr = ShrakeRupley()
    sr.compute(model, level='R')
    protein_chains = []
    for ch in model.get_chains():
        cid = str(ch.id)
        if protein_chain_filter is not None and cid not in protein_chain_filter:
            continue
        if any(blfd._is_aa_res(r) for r in ch):
            protein_chains.append(ch)
    lookup = {}
    all_residue_centers = {}
    surface_keys = set()
    for ch in protein_chains:
        rr, _ = blfd._collect_residue_atoms(ch, blfd._is_aa_res)
        for r in rr:
            key = (str(ch.id), int(r.id[1]))
            lookup[key] = r
            all_residue_centers[key] = blfd._residue_center(r)
            if float(getattr(r, 'sasa', 0.0)) > 5.0:
                surface_keys.add(key)
    return {
        'protein_chains': protein_chains,
        'lookup': lookup,
        'all_residue_centers': all_residue_centers,
        'surface_keys': surface_keys,
    }


def _expand_seed_residues(
    seed_keys: set[tuple[str, int]],
    all_residue_centers: dict[tuple[str, int], np.ndarray],
    allowed_chains: set[str] | None,
    radius: float = 5.0,
) -> set[tuple[str, int]]:
    if not seed_keys:
        return set()
    expanded = set(seed_keys)
    seed_centers = np.asarray([all_residue_centers[k] for k in sorted(seed_keys) if k in all_residue_centers], dtype=np.float32)
    if seed_centers.size == 0:
        return expanded
    center_keys = [k for k in all_residue_centers.keys() if allowed_chains is None or k[0] in allowed_chains]
    if not center_keys:
        return expanded
    center_mat = np.asarray([all_residue_centers[k] for k in center_keys], dtype=np.float32)
    if blfd._cdist is not None:
        min_d = blfd._cdist(center_mat, seed_centers).min(axis=1)
    else:
        min_d = np.sqrt(((center_mat[:, None, :] - seed_centers[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    for i, d in enumerate(min_d):
        if float(d) <= float(radius):
            expanded.add(center_keys[i])
    return expanded


def _merge_tiny_clusters(
    clusters: list[set[tuple[str, int]]],
    all_residue_centers: dict[tuple[str, int], np.ndarray],
    min_cluster_size: int = 2,
    merge_cutoff: float = 10.0,
) -> list[set[tuple[str, int]]]:
    if not clusters:
        return []
    large = [set(c) for c in clusters if len(c) >= int(min_cluster_size)]
    tiny = [set(c) for c in clusters if len(c) < int(min_cluster_size)]
    if not large:
        return [set().union(*clusters)]

    def _centroid(keys: set[tuple[str, int]]) -> np.ndarray:
        pts = np.asarray([all_residue_centers[k] for k in sorted(keys) if k in all_residue_centers], dtype=np.float32)
        return pts.mean(axis=0) if len(pts) > 0 else np.zeros((3,), dtype=np.float32)

    large_centroids = [_centroid(c) for c in large]
    for comp in tiny:
        cc = _centroid(comp)
        dists = [blfd._distance(cc, lc) for lc in large_centroids]
        if not dists:
            large.append(set(comp))
            large_centroids.append(cc)
            continue
        best_idx = int(np.argmin(np.asarray(dists, dtype=np.float32)))
        if float(dists[best_idx]) <= float(merge_cutoff):
            large[best_idx].update(comp)
            large_centroids[best_idx] = _centroid(large[best_idx])
        else:
            large.append(set(comp))
            large_centroids.append(cc)
    return large


def _filter_complex_site_clusters(
    clusters: list[set[tuple[str, int]]],
    min_cluster_size: int = 2,
) -> list[set[tuple[str, int]]]:
    kept = [set(c) for c in clusters if len(c) >= int(min_cluster_size)]
    if kept:
        return kept
    if not clusters:
        return []
    # If everything is tiny, keep only the largest component rather than many
    # single-residue fragments.
    biggest = max((set(c) for c in clusters), key=lambda x: len(x))
    return [biggest]


def _keep_site_for_training(branch: str, interface_residue_count: int, patch_node_count: int) -> bool:
    branch = str(branch)
    iface = int(interface_residue_count)
    patch = int(patch_node_count)
    if branch == 'literature_af3':
        if iface <= 1:
            return False
        if iface == 2 and patch < 8:
            return False
        return True
    if branch == 'rcsb_real':
        if iface <= 1 and patch < 6:
            return False
        return True
    return iface > 0


def _load_chain_specific_sites(
    row: dict[str, Any],
    cutoff: float = 5.0,
    seed_expand_radius: float = 5.0,
    min_cluster_size: int = 2,
    merge_cutoff: float = 8.0,
    target_dna_chain_id: str | None = None,
) -> list[dict[str, Any]]:
    complex_path = Path(str(row['complex_structure_path']))
    pure_path = Path(str(row['pure_protein_path']))
    complex_model = next(sm._load_structure(complex_path).get_models())
    pure_model = next(sm._load_structure(pure_path).get_models())
    complex_protein = sm._collect_chain_residues(complex_model)
    pure_protein = sm._collect_chain_residues(pure_model)
    protein_chain_filter = None
    source_entity_id = str(row.get('source_entity_id', '') or '')
    if source_entity_id and complex_path.suffix.lower() == '.cif':
        entity_by_chain = sm._protein_chain_entity_map(complex_path)
        protein_chain_filter = {cid for cid, eid in entity_by_chain.items() if eid == source_entity_id}
        if not protein_chain_filter:
            protein_chain_filter = None

    chain_contact_union = sm._contact_residues(complex_model, protein_chain_filter, cutoff=float(cutoff))
    contact_by_chain: dict[str, set[tuple[str, int]]] = {}
    for ck in chain_contact_union:
        contact_by_chain.setdefault(ck[0], set()).add(ck)

    used_targets: set[str] = set()
    full_mapping: dict[tuple[str, int], tuple[str, int]] = {}
    for src_chain_id, src_contact_keys in sorted(contact_by_chain.items()):
        src_res = complex_protein.get(src_chain_id)
        if not src_res:
            continue
        best = sm._best_chain_match(src_chain_id, src_res, pure_protein, used_targets)
        if best is None:
            continue
        tgt_chain_id, chain_mapping, _metrics = best
        used_targets.add(tgt_chain_id)
        full_mapping.update(chain_mapping)

    complex_surface_ctx = _build_complex_surface_context(complex_model, protein_chain_filter=protein_chain_filter)
    sites = []
    dna_chains = sm._collect_dna_chains(complex_model)
    for dch in dna_chains:
        if target_dna_chain_id and str(dch.id) != str(target_dna_chain_id):
            continue
        dna_res, _ = blfd._collect_residue_atoms(dch, blfd._is_dna_res)
        if not dna_res:
            continue
        contact_rows = _collect_contact_rows_for_chain(
            [r for ch in complex_protein.values() for r in ch if protein_chain_filter is None or str(r.get_parent().id) in protein_chain_filter],
            dch,
            cutoff=float(cutoff),
        )
        if not contact_rows:
            continue
        complex_contact_keys = {(str(r['protein_chain']), int(r['protein_resseq'])) for r in contact_rows}
        allowed_chains = {ch for ch, _ in complex_contact_keys}
        expanded_complex_keys = _expand_seed_residues(
            complex_contact_keys,
            complex_surface_ctx['all_residue_centers'],
            allowed_chains=allowed_chains,
            radius=float(seed_expand_radius),
        )
        clusters = blfd._site_clusters_3d_surface(
            contact_res_keys=expanded_complex_keys,
            all_residue_centers=complex_surface_ctx['all_residue_centers'],
            surface_keys={k for k in complex_surface_ctx['surface_keys'] if k[0] in allowed_chains},
            link_cutoff=8.0,
        )
        clusters = _merge_tiny_clusters(
            clusters,
            complex_surface_ctx['all_residue_centers'],
            min_cluster_size=int(min_cluster_size),
            merge_cutoff=float(merge_cutoff),
        )
        clusters = _filter_complex_site_clusters(
            clusters,
            min_cluster_size=int(min_cluster_size),
        )
        for cidx, comp in enumerate(clusters, start=1):
            pure_contact_keys = {full_mapping[k] for k in comp if k in full_mapping}
            if not pure_contact_keys:
                continue
            sites.append(
                {
                    'dna_chain_id': str(dch.id),
                    'complex_contact_keys': set(comp),
                    'pure_contact_keys': pure_contact_keys,
                    'dna_length_chain': int(len(dna_res)),
                    'site_cluster_index': int(cidx),
                }
            )
    return sites


def _standardize_esm_map(esm2_by_res: dict, target_dim: int, seed: int) -> tuple[dict, int]:
    if not esm2_by_res:
        return {}, 0
    keys = list(esm2_by_res.keys())
    mat = np.stack([np.asarray(esm2_by_res[k], dtype=np.float32) for k in keys], axis=0)
    orig_dim = int(mat.shape[1])
    if target_dim < orig_dim:
        proj = blfd._build_esm_projection(orig_dim, target_dim, seed=seed)
        mat = blfd._apply_esm_projection(mat, proj)
        dim = target_dim
    elif target_dim > orig_dim:
        mat = blfd._standardize_esm_dim_array(mat, target_dim=target_dim)
        dim = target_dim
    else:
        mat = blfd._standardize_esm_dim_array(mat, target_dim=orig_dim)
        dim = orig_dim
    return {k: mat[i] for i, k in enumerate(keys)}, dim


def _prepare_protein_context(
    pure_path: Path,
    pure_protein_id: str,
    esm_encoder,
    esm2_target_dim: int,
    seed: int,
    runtime_root: Path,
    apbs_exe: str,
    strict_physics: bool,
) -> dict[str, Any]:
    structure = _load_structure(pure_path)
    model = next(structure.get_models())
    protein_chains = [c for c in model.get_chains() if any(blfd._is_aa_res(r) for r in c)]
    if not protein_chains:
        raise RuntimeError('missing_protein_chain')

    sr = ShrakeRupley()
    sr.compute(model, level='R')

    physics_by_res = None
    physics_residue_map = {}
    if strict_physics:
        phys_root = runtime_root / 'runtime_physics' / pure_protein_id
        physics_by_res, phys_err, physics_residue_map = blfd._compute_physics_by_residue(
            pure_protein_id,
            model,
            phys_root,
            apbs_exe=apbs_exe,
            no_fallbacks=True,
            allow_split=True,
            verbose=False,
        )
        if phys_err is not None or physics_by_res is None:
            raise RuntimeError(f'physics_failed:{phys_err}')

    esm2_by_res = {}
    esm_dim = 0
    if esm_encoder is not None:
        esm2_by_res, dim_local = blfd._build_esm2_by_residue(protein_chains, esm_encoder)
        if not esm2_by_res:
            raise RuntimeError('missing_esm_embeddings')
        esm2_by_res, esm_dim = _standardize_esm_map(esm2_by_res, target_dim=int(esm2_target_dim), seed=seed)

    prot_res = []
    for ch in protein_chains:
        rr, _ = blfd._collect_residue_atoms(ch, blfd._is_aa_res)
        prot_res.extend(rr)
    lookup = {(r.get_parent().id, int(r.id[1])): r for r in prot_res}
    all_residue_centers = {k: blfd._residue_center(r) for k, r in lookup.items()}
    adsorption_regions = blfd._build_adsorption_regions(protein_chains, physics_by_res=physics_by_res, seed_radius=10.0, patch_expand=8.0)
    return {
        'model': model,
        'protein_chains': protein_chains,
        'lookup': lookup,
        'all_residue_centers': all_residue_centers,
        'esm2_by_res': esm2_by_res,
        'esm_dim': int(esm_dim),
        'physics_by_res': physics_by_res,
        'physics_residue_map': physics_residue_map,
        'adsorption_regions': adsorption_regions,
    }


def _prepare_complex_protein_context(
    complex_path: Path,
    complex_id: str,
    site_chain_filter: set[str] | None,
    esm_encoder,
    esm2_target_dim: int,
    seed: int,
    runtime_root: Path,
    apbs_exe: str,
    strict_physics: bool,
) -> dict[str, Any]:
    structure = _load_structure(complex_path)
    model = next(structure.get_models())
    protein_chains = []
    for c in model.get_chains():
        cid = str(c.id)
        if site_chain_filter is not None and cid not in site_chain_filter:
            continue
        if any(blfd._is_aa_res(r) for r in c):
            protein_chains.append(c)
    if not protein_chains:
        raise RuntimeError('missing_complex_protein_chain')

    sr = ShrakeRupley()
    sr.compute(model, level='R')

    physics_by_res = None
    physics_residue_map = {}
    if strict_physics:
        phys_root = runtime_root / 'runtime_physics_fallback' / complex_id
        physics_by_res, phys_err, physics_residue_map = blfd._compute_physics_by_residue(
            complex_id,
            model,
            phys_root,
            apbs_exe=apbs_exe,
            no_fallbacks=True,
            allow_split=True,
            verbose=False,
        )
        if phys_err is not None or physics_by_res is None:
            raise RuntimeError(f'physics_failed:{phys_err}')

    esm2_by_res = {}
    esm_dim = 0
    if esm_encoder is not None:
        esm2_by_res, dim_local = blfd._build_esm2_by_residue(protein_chains, esm_encoder)
        if not esm2_by_res:
            raise RuntimeError('missing_esm_embeddings')
        esm2_by_res, esm_dim = _standardize_esm_map(esm2_by_res, target_dim=int(esm2_target_dim), seed=seed)

    prot_res = []
    for ch in protein_chains:
        rr, _ = blfd._collect_residue_atoms(ch, blfd._is_aa_res)
        prot_res.extend(rr)
    lookup = {(r.get_parent().id, int(r.id[1])): r for r in prot_res}
    all_residue_centers = {k: blfd._residue_center(r) for k, r in lookup.items()}
    adsorption_regions = blfd._build_adsorption_regions(protein_chains, physics_by_res=physics_by_res, seed_radius=10.0, patch_expand=8.0)
    return {
        'model': model,
        'protein_chains': protein_chains,
        'lookup': lookup,
        'all_residue_centers': all_residue_centers,
        'esm2_by_res': esm2_by_res,
        'esm_dim': int(esm_dim),
        'physics_by_res': physics_by_res,
        'physics_residue_map': physics_residue_map,
        'adsorption_regions': adsorption_regions,
    }


def _build_with_complex_fallback(
    row: dict[str, Any],
    esm_encoder,
    esm2_target_dim: int,
    seed: int,
    out_dir: Path,
    apbs_exe: str,
    strict_physics: bool,
    complex_sup: dict[str, Any],
) -> dict[str, Any] | None:
    complex_contact_keys = _parse_residue_keys(str(row.get('complex_contact_residues', '')))
    site_chain_filter = {ch for ch, _ in complex_contact_keys}
    fallback_ctx = _prepare_complex_protein_context(
        complex_path=Path(str(row['complex_structure_path'])),
        complex_id=str(row['complex_id']),
        site_chain_filter=site_chain_filter,
        esm_encoder=esm_encoder,
        esm2_target_dim=int(esm2_target_dim),
        seed=int(seed),
        runtime_root=out_dir,
        apbs_exe=str(apbs_exe),
        strict_physics=bool(strict_physics),
    )
    return _build_graph_from_site(
        fallback_ctx,
        complex_contact_keys,
        site_name='S1',
        dna_length=int(row.get('dna_length', 0) or 0),
        complex_sup=complex_sup,
        allowed_patch_chains=set(site_chain_filter),
    )


def _build_graph_from_site(
    ctx: dict[str, Any],
    site_keys: set[tuple[str, int]],
    site_name: str,
    dna_length: int,
    complex_sup: dict[str, Any] | None = None,
    allowed_patch_chains: set[str] | None = None,
) -> dict[str, Any] | None:
    lookup = ctx['lookup']
    all_residue_centers = ctx['all_residue_centers']
    esm2_by_res = ctx['esm2_by_res']
    esm_dim = int(ctx['esm_dim'])
    physics_by_res = ctx['physics_by_res']
    physics_residue_map = ctx['physics_residue_map']

    site_keys = {k for k in site_keys if k in lookup and k in all_residue_centers}
    if not site_keys:
        return None
    patch_expand = 8.0
    site_centers = np.asarray([all_residue_centers[k] for k in sorted(site_keys)], dtype=np.float32)
    center_keys = list(all_residue_centers.keys())
    center_mat = np.asarray([all_residue_centers[k] for k in center_keys], dtype=np.float32)
    if blfd._cdist is not None:
        min_d = blfd._cdist(center_mat, site_centers).min(axis=1)
    else:
        min_d = np.sqrt(((center_mat[:, None, :] - site_centers[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    node_keys = []
    for i, d in enumerate(min_d):
        key = center_keys[i]
        if key not in lookup:
            continue
        if allowed_patch_chains is not None and key[0] not in allowed_patch_chains:
            continue
        if float(d) <= patch_expand:
            node_keys.append(key)
    node_keys = sorted(node_keys, key=lambda x: (x[0], x[1]))
    if not node_keys:
        node_keys = [k for k in sorted(site_keys) if k in lookup and (allowed_patch_chains is None or k[0] in allowed_patch_chains)]
    if not node_keys:
        return None

    x_lock_list = []
    x_esm_list = []
    esm_valid_list = []
    pos_list = []
    for k in node_keys:
        res = lookup[k]
        rn = res.get_resname().strip().upper()
        oh = np.zeros(len(blfd.AA_3), dtype=np.float32)
        oh[blfd.AA_INDEX[rn]] = 1.0
        charge = blfd.CHARGE.get(rn, 0.0)
        hydro = (blfd.HYDRO.get(rn, 0.0) + 4.5) / 9.0
        donor = 1.0 if rn in blfd.DONOR_SET else 0.0
        acceptor = 1.0 if rn in blfd.ACCEPTOR_SET else 0.0
        aromatic = 1.0 if rn in blfd.AROMATIC_SET else 0.0
        sasa = float(getattr(res, 'sasa', 0.0))
        sasa_n = min(sasa / 250.0, 1.0)
        surface = 1.0 if sasa > 5.0 else 0.0
        atoms = list(res.get_atoms())
        bfac = np.mean([float(a.get_bfactor()) for a in atoms]) if atoms else 0.0
        bfac_n = min(max(bfac / 80.0, 0.0), 1.0)
        center = blfd._residue_center(res)
        neigh = 0
        for kk in node_keys:
            if kk == k:
                continue
            if blfd._distance(center, all_residue_centers[kk]) <= 8.0:
                neigh += 1
        pocketness = 1.0 / (1.0 + neigh)
        if physics_by_res is not None:
            pv = physics_by_res.get(k, None)
            if pv is None and physics_residue_map:
                mk = physics_residue_map.get(k)
                if mk is not None:
                    pv = physics_by_res.get(mk, None)
            if pv is None:
                raise RuntimeError(f'missing_physics:{k[0]}:{k[1]}')
            charge = float(pv['electric_n'])
            hydro = float(pv['hydro_n'])
            donor = float(pv['donor_frac']) if rn in blfd.DONOR_SET else 0.0
            acceptor = float(pv['acceptor_frac']) if rn in blfd.ACCEPTOR_SET else 0.0
            sasa_n = float(pv['sasa_n'])
            pocketness = float(pv['pocket_frac'])
        lock_feat = np.concatenate([
            oh,
            np.array([charge, hydro, donor, acceptor, aromatic, sasa_n, surface, bfac_n, pocketness], dtype=np.float32),
        ])
        esm_feat = np.zeros((esm_dim,), dtype=np.float32)
        esm_valid = 0.0
        if esm_dim > 0:
            e = esm2_by_res.get(k, None)
            if e is None:
                raise RuntimeError(f'missing_esm:{k[0]}:{k[1]}')
            esm_feat = np.asarray(e, dtype=np.float32)
            esm_valid = 1.0
        x_lock_list.append(lock_feat)
        x_esm_list.append(esm_feat)
        esm_valid_list.append(esm_valid)
        pos_list.append(center)

    x_lock = np.asarray(x_lock_list, dtype=np.float32)
    x_lock_base = x_lock.copy()
    x_esm = np.asarray(x_esm_list, dtype=np.float32) if esm_dim > 0 else np.zeros((len(node_keys), 0), dtype=np.float32)
    esm_valid_mask = np.asarray(esm_valid_list, dtype=np.float32)
    pos = np.asarray(pos_list, dtype=np.float32)
    if pos.shape[0] > 0:
        geo_feats = np.stack([blfd._local_geom_features(pos, i, radius=8.0) for i in range(pos.shape[0])], axis=0)
        x_lock = np.concatenate([x_lock, geo_feats.astype(np.float32)], axis=1)
    center = pos.mean(axis=0, keepdims=True).astype(np.float32) if pos.size > 0 else np.zeros((1, 3), dtype=np.float32)
    pos_centered = (pos - center).astype(np.float32)
    edge_index, edge_attr, local_frames, local_frame_mask = blfd._build_pair_edges(pos_centered, cutoff=10.0, rbf_bins=32, rbf_high=None)

    node_contact_mask = np.asarray([1.0 if k in site_keys else 0.0 for k in node_keys], dtype=np.float32)
    min_contact_dist = np.full((len(node_keys),), fill_value=20.0, dtype=np.float32)
    for idx, key in enumerate(node_keys):
        if key in site_keys:
            min_contact_dist[idx] = 0.0
        else:
            d = min(blfd._distance(all_residue_centers[key], all_residue_centers[kk]) for kk in site_keys)
            min_contact_dist[idx] = float(d)

    if complex_sup is not None:
        dna_backbone_pos = (complex_sup['dna_trace'] - center).astype(np.float32) if complex_sup['dna_trace'].size > 0 else np.zeros((0, 3), dtype=np.float32)
        dna_base_centroid = (complex_sup['dna_base_centroids'] - center).astype(np.float32) if complex_sup['dna_base_centroids'].size > 0 else np.zeros((0, 3), dtype=np.float32)
        dna_base_normal = complex_sup['dna_base_normals'].astype(np.float32)
        dna_glyco_vec = complex_sup['dna_glyco_vecs'].astype(np.float32)
        dna_base_valid = complex_sup['dna_base_valid'].astype(np.float32)
        dna_base_onehot = complex_sup['dna_base_onehot'].astype(np.float32)
        dna_contact_mask = complex_sup['dna_contact_mask'].astype(np.float32)
        dna_proximity_mask = complex_sup['dna_prox']['proximity_mask'].astype(np.float32)
        dna_proximity_topk_mask = complex_sup['dna_prox']['proximity_topk_mask'].astype(np.float32)
        dna_supervision_available = 1
        dna_length = int(complex_sup.get('dna_length_complex', len(dna_contact_mask)))
    else:
        dna_length = int(max(0, dna_length))
        dna_backbone_pos = np.zeros((0, 3), dtype=np.float32)
        dna_contact_mask = np.zeros((dna_length,), dtype=np.float32)
        dna_proximity_mask = np.zeros((dna_length,), dtype=np.float32)
        dna_proximity_topk_mask = np.zeros((dna_length,), dtype=np.float32)
        dna_base_centroid = np.zeros((dna_length, 3), dtype=np.float32)
        dna_base_normal = np.zeros((dna_length, 3), dtype=np.float32)
        dna_glyco_vec = np.zeros((dna_length, 3), dtype=np.float32)
        dna_base_valid = np.zeros((dna_length,), dtype=np.float32)
        dna_base_onehot = np.zeros((dna_length, len(blfd.DNA_BASES)), dtype=np.float32)
        dna_supervision_available = 0

    if len(site_keys) > 0:
        ext = x_lock_base[node_contact_mask > 0.5, -9:]
        charge_feat_mean = float(np.mean(ext[:, 0])) if len(ext) > 0 else 0.0
        hydro_feat_mean = blfd._clip01(float(np.mean(ext[:, 1]))) if len(ext) > 0 else 0.0
        donor_mean = blfd._clip01(float(np.mean(ext[:, 2]))) if len(ext) > 0 else 0.0
        acceptor_mean = blfd._clip01(float(np.mean(ext[:, 3]))) if len(ext) > 0 else 0.0
        bfac_mean = blfd._clip01(float(np.mean(ext[:, 7]))) if len(ext) > 0 else 0.0
        pocket_mean = blfd._clip01(float(np.mean(ext[:, 8]))) if len(ext) > 0 else 0.0
    else:
        charge_feat_mean = hydro_feat_mean = donor_mean = acceptor_mean = bfac_mean = pocket_mean = 0.0
    iface_pos = pos_centered[node_contact_mask > 0.5]
    flatness = blfd._pca_flatness_score(iface_pos)
    positive_patch_score = blfd._clip01((charge_feat_mean + 1.0) / 2.0)
    hydrophobic_patch_score = blfd._clip01(0.6 * hydro_feat_mean + 0.4 * 0.0)
    na_binding_motif_proxy = blfd._clip01(0.35 * positive_patch_score + 0.25 * donor_mean + 0.15 * acceptor_mean + 0.15 * pocket_mean + 0.10 * flatness)
    idr_flex_proxy = blfd._clip01(0.55 * bfac_mean + 0.45 * (1.0 - hydrophobic_patch_score))
    offtarget_risk_score = blfd._clip01(0.30 * positive_patch_score + 0.25 * hydrophobic_patch_score + 0.25 * na_binding_motif_proxy + 0.20 * idr_flex_proxy)

    graph = {
        'site_id': site_name,
        'x': torch.tensor(x_lock, dtype=torch.float32),
        'x_lock': torch.tensor(x_lock, dtype=torch.float32),
        'x_esm': torch.tensor(x_esm, dtype=torch.float32),
        'esm_valid_mask': torch.tensor(esm_valid_mask, dtype=torch.float32),
        'pos': torch.tensor(pos_centered, dtype=torch.float32),
        'edge_index': torch.tensor(edge_index, dtype=torch.long),
        'edge_attr': torch.tensor(edge_attr, dtype=torch.float32),
        'local_frames': torch.tensor(local_frames, dtype=torch.float32),
        'local_frame_mask': torch.tensor(local_frame_mask, dtype=torch.float32),
        'dna_backbone_pos': torch.tensor(dna_backbone_pos, dtype=torch.float32),
        'node_contact_mask': torch.tensor(node_contact_mask, dtype=torch.float32),
        'node_min_contact_dist': torch.tensor(min_contact_dist, dtype=torch.float32),
        'dna_proximity_mask': torch.tensor(dna_proximity_mask, dtype=torch.float32),
        'dna_proximity_topk_mask': torch.tensor(dna_proximity_topk_mask, dtype=torch.float32),
        'dna_contact_mask': torch.tensor(dna_contact_mask, dtype=torch.float32),
        'dna_base_centroid': torch.tensor(dna_base_centroid, dtype=torch.float32),
        'dna_base_normal': torch.tensor(dna_base_normal, dtype=torch.float32),
        'dna_glyco_vec': torch.tensor(dna_glyco_vec, dtype=torch.float32),
        'dna_base_valid_mask': torch.tensor(dna_base_valid, dtype=torch.float32),
        'dna_base_onehot': torch.tensor(dna_base_onehot, dtype=torch.float32),
    }
    meta = {
        'site_id': site_name,
        'interface_residue_count': int(len(site_keys)),
        'patch_node_count': int(len(node_keys)),
        'lock_feature_dim': int(x_lock.shape[1]),
        'esm_feature_dim': int(x_esm.shape[1]),
        'edge_feature_dim': int(edge_attr.shape[1]) if edge_attr.ndim == 2 else 0,
        'site_flatness_pca': round(float(flatness), 4),
        'positive_patch_score': round(float(positive_patch_score), 4),
        'hydrophobic_patch_score': round(float(hydrophobic_patch_score), 4),
        'na_binding_motif_proxy': round(float(na_binding_motif_proxy), 4),
        'idr_flex_proxy': round(float(idr_flex_proxy), 4),
        'offtarget_risk_score': round(float(offtarget_risk_score), 4),
        'physics_mode': 'atom_tools' if physics_by_res is not None else 'proxy',
        'dna_supervision_available': int(dna_supervision_available),
        'dna_supervision_length': int(dna_length),
        'dna_feature_usage': 'target_only',
        'feature_source': 'pure_protein',
        'feature_fallback_used': 0,
    }
    return {'graph': graph, 'meta': meta}


def main() -> None:
    ap = argparse.ArgumentParser(description='Build finetune pure-protein graph dataset from evidence-level metadata + site mapping.')
    ap.add_argument('--master_metadata', default='01_raw_data/finetune/finetune_master_metadata.parquet')
    ap.add_argument('--site_mapping', default='01_raw_data/finetune/finetune_site_mapping.parquet')
    ap.add_argument('--output_dir', default='03_training_data/finetune')
    ap.add_argument('--clean_output', action='store_true', help='Remove stale output files in output_dir before building.')
    ap.add_argument('--esm_backend', default='fair_esm', choices=['fair_esm', 'transformers'])
    ap.add_argument('--esm_model_name', default='esm2_t30_150M_UR50D')
    ap.add_argument('--esm_device', default='cpu')
    ap.add_argument('--esm2_target_dim', type=int, default=64)
    ap.add_argument('--strict_physics', action='store_true', default=True)
    ap.add_argument('--no_hotspot', action='store_true', help='Disable adsorption hotspot negatives/source graphs.')
    ap.add_argument('--apbs_exe', default=str(Path(__file__).resolve().parents[2] / "third_party/APBS-3.0.0_Windows/bin/apbs.exe"))
    ap.add_argument('--enable_hotspot', action='store_true')
    ap.add_argument('--hotspot_topk', type=int, default=2)
    ap.add_argument('--max_records', type=int, default=0)
    ap.add_argument('--parallel_shards', type=int, default=1, help='Run shard-based parallel workers by pure_protein_id.')
    ap.add_argument('--shard_index', type=int, default=-1, help='Internal shard index for subprocess workers.')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--verbose', action='store_true', help='Enable concise progress logs.')
    ap.add_argument('--quiet', dest='verbose', action='store_false', help='Disable progress logs.')
    ap.set_defaults(verbose=True)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    if bool(args.clean_output) and out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    graphs_dir = out_dir / 'graphs'
    graphs_dir.mkdir(parents=True, exist_ok=True)

    df_meta = pd.read_parquet(args.master_metadata) if str(args.master_metadata).lower().endswith('.parquet') else pd.read_csv(args.master_metadata)
    df_map = pd.read_parquet(args.site_mapping) if str(args.site_mapping).lower().endswith('.parquet') else pd.read_csv(args.site_mapping)
    df = df_meta.merge(
        df_map[['record_id', 'pure_contact_residues', 'complex_contact_residues', 'mapping_status']],
        on='record_id',
        how='inner',
        suffixes=('', '_site'),
    )
    df = df[df['mapping_status_site'].astype(str).str.lower().isin({'excellent','good','partial','poor'})].copy()
    df = df.sort_values(['pure_protein_id', 'record_id']).reset_index(drop=True)
    if int(args.max_records) > 0:
        df = df.head(int(args.max_records)).copy()

    if int(args.parallel_shards) > 1 and int(args.shard_index) < 0:
        _log("==== Parallel Finetune Graph Build ====", args.verbose)
        proteins = sorted(df['pure_protein_path'].astype(str).unique().tolist())
        shard_buckets = [[] for _ in range(int(args.parallel_shards))]
        for i, p in enumerate(proteins):
            shard_buckets[i % int(args.parallel_shards)].append(p)
        shard_dirs = []
        for shard_idx, shard_paths in enumerate(shard_buckets):
            if not shard_paths:
                continue
            shard_dir = Path(f"{args.output_dir}_shard{shard_idx}")
            shard_dirs.append(shard_dir)
            if shard_dir.exists():
                shutil.rmtree(shard_dir, ignore_errors=True)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                '--master_metadata', str(args.master_metadata),
                '--site_mapping', str(args.site_mapping),
                '--output_dir', str(shard_dir),
                '--esm_backend', str(args.esm_backend),
                '--esm_model_name', str(args.esm_model_name),
                '--esm_device', str(args.esm_device),
                '--esm2_target_dim', str(args.esm2_target_dim),
                '--apbs_exe', str(args.apbs_exe),
                '--hotspot_topk', str(args.hotspot_topk),
                '--seed', str(args.seed),
                '--parallel_shards', str(args.parallel_shards),
                '--shard_index', str(shard_idx),
            ]
            if bool(args.strict_physics):
                cmd.append('--strict_physics')
            if bool(args.no_hotspot):
                cmd.append('--no_hotspot')
            if bool(args.enable_hotspot):
                cmd.append('--enable_hotspot')
            if bool(args.verbose):
                cmd.append('--verbose')
            else:
                cmd.append('--quiet')
            _log(f"[SPAWN] shard={shard_idx}/{args.parallel_shards} proteins={len(shard_paths)} out={shard_dir}", args.verbose)
            proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))
            shard_dirs[-1] = (shard_dir, proc)
        failed = False
        final_shard_dirs = []
        for shard_dir, proc in shard_dirs:
            code = proc.wait()
            final_shard_dirs.append(shard_dir)
            if code != 0:
                failed = True
                _log(f"ERROR !! shard_failed out={shard_dir} code={code}", args.verbose)
        if failed:
            raise RuntimeError('One or more finetune graph shards failed.')
        _merge_shard_outputs(final_shard_dirs, out_dir, verbose=bool(args.verbose))
        return

    if int(args.parallel_shards) > 1 and int(args.shard_index) >= 0:
        proteins = sorted(df['pure_protein_path'].astype(str).unique().tolist())
        shard_paths = {p for i, p in enumerate(proteins) if i % int(args.parallel_shards) == int(args.shard_index)}
        df = df[df['pure_protein_path'].astype(str).isin(shard_paths)].copy().reset_index(drop=True)
        _log(f"==== Shard {args.shard_index}/{args.parallel_shards}: rows={len(df)} proteins={len(shard_paths)} ====", args.verbose)

    _log("==== Start Finetune Graph Build ====", args.verbose)
    _log(f"[INIT] rows={len(df)} output={out_dir}", args.verbose)
    _log(
        f"[INIT] strict_physics={bool(args.strict_physics)} esm_backend={args.esm_backend} esm_device={args.esm_device}",
        args.verbose,
    )
    _log(
        f"[INIT] unique_pure_proteins={df['pure_protein_id'].astype(str).nunique()} unique_complexes={df['complex_id'].astype(str).nunique()}",
        args.verbose,
    )

    esm_encoder = None
    if args.esm_backend == 'fair_esm':
        esm_encoder = blfd._FairESMEncoder(model_name=args.esm_model_name, device=args.esm_device)
    elif args.esm_backend == 'transformers':
        esm_encoder = blfd._ESM2Encoder(model_name=args.esm_model_name, device=args.esm_device)

    rows = []
    errors = []
    processed_complex_supervision: dict[str, dict[str, Any]] = {}
    protein_groups = list(df.groupby('pure_protein_path', sort=True))

    for group_idx, (pure_path_str, grp) in enumerate(protein_groups, start=1):
        pure_path = Path(str(pure_path_str))
        pure_id = str(grp.iloc[0]['pure_protein_id'])
        _log(f"[1] Protein {group_idx}/{len(protein_groups)} pure_id={pure_id} rows={len(grp)}", args.verbose)
        try:
            ctx = _prepare_protein_context(
                pure_path=pure_path,
                pure_protein_id=pure_id,
                esm_encoder=esm_encoder,
                esm2_target_dim=int(args.esm2_target_dim),
                seed=int(args.seed),
                runtime_root=out_dir,
                apbs_exe=str(args.apbs_exe),
                strict_physics=bool(args.strict_physics),
            )
        except Exception as e:
            _log(f"ERROR !! context pure_id={pure_id} err={e}", args.verbose)
            for _, r in grp.iterrows():
                errors.append({'record_id': str(r['record_id']), 'stage': 'context', 'error': str(e)})
            continue
        group_ok = 0
        group_err = 0
        for row_idx, (_, r) in enumerate(grp.iterrows(), start=1):
            record_id = str(r['record_id'])
            complex_sup = None
            complex_key = f"{record_id}::{r.get('complex_structure_path','')}"
            if row_idx == 1 or row_idx == len(grp) or row_idx % 10 == 0:
                _log(f"[2] record={record_id} ({row_idx}/{len(grp)})", args.verbose)
            try:
                chain_key = str(r.get('dna_chain_id', '') or '')
                complex_sup_key = (complex_key, chain_key)
                if complex_sup_key not in processed_complex_supervision:
                    processed_complex_supervision[complex_sup_key] = _prepare_complex_supervision(
                        complex_path=Path(str(r['complex_structure_path'])),
                        complex_contact_keys=_parse_residue_keys(str(r.get('complex_contact_residues', ''))),
                        dna_proximity_k=12,
                        target_dna_chain_id=chain_key or None,
                    )
                complex_sup = processed_complex_supervision[complex_sup_key]
            except Exception as e:
                _log(f"ERROR !! graph record={record_id} err={e}", args.verbose)
                errors.append({'record_id': record_id, 'stage': 'graph', 'error': str(e)})
                group_err += 1
                continue

            built_any = False
            branch = str(r.get('branch', ''))
            site_specs: list[dict[str, Any]] = []
            if branch == 'rcsb_real':
                chain_sites = _load_chain_specific_sites(
                    r.to_dict(),
                    cutoff=5.0,
                    seed_expand_radius=5.0,
                    min_cluster_size=2,
                    merge_cutoff=10.0,
                    target_dna_chain_id=str(r.get('dna_chain_id', '') or '') or None,
                )
                for chain_site in chain_sites:
                    pure_keys = set(chain_site.get('pure_contact_keys', set()))
                    if not pure_keys:
                        continue
                    allowed_patch_chains = {ch for ch, _ in pure_keys}
                    site_specs.append(
                        {
                            'site_keys': pure_keys,
                            'site_name': f"S{int(chain_site.get('site_cluster_index', 1))}",
                            'site_id': f"{chain_site['dna_chain_id']}_S{int(chain_site.get('site_cluster_index', 1))}",
                            'site_origin': 'evidence_site',
                            'dna_chain_id': str(chain_site['dna_chain_id']),
                            'site_cluster_index': int(chain_site.get('site_cluster_index', 1)),
                            'feature_source': 'pure_protein',
                            'feature_fallback_used': 0,
                            'allowed_patch_chains': allowed_patch_chains,
                            'dna_length': int(chain_site.get('dna_length_chain', r.get('dna_length', 0) or 0)),
                            'complex_contact_residues': _stringify_residue_keys(set(chain_site.get('complex_contact_keys', set()))),
                            'pure_contact_residues': _stringify_residue_keys(set(pure_keys)),
                        }
                    )
            else:
                complex_contact_keys = _parse_residue_keys(str(r.get('complex_contact_residues', '')))
                if complex_contact_keys:
                    complex_model = next(sm._load_structure(Path(str(r['complex_structure_path']))).get_models())
                    pure_model = next(sm._load_structure(Path(str(r['pure_protein_path']))).get_models())
                    complex_protein = sm._collect_chain_residues(complex_model)
                    pure_protein = sm._collect_chain_residues(pure_model)
                    contact_by_chain: dict[str, set[tuple[str, int]]] = {}
                    for ck in complex_contact_keys:
                        contact_by_chain.setdefault(ck[0], set()).add(ck)
                    used_targets: set[str] = set()
                    full_mapping: dict[tuple[str, int], tuple[str, int]] = {}
                    for src_chain_id, src_contact_keys in sorted(contact_by_chain.items()):
                        src_res = complex_protein.get(src_chain_id)
                        if not src_res:
                            continue
                        best = sm._best_chain_match(src_chain_id, src_res, pure_protein, used_targets)
                        if best is None:
                            continue
                        tgt_chain_id, chain_mapping, _metrics = best
                        used_targets.add(tgt_chain_id)
                        full_mapping.update(chain_mapping)
                    complex_surface_ctx = _build_complex_surface_context(complex_model, protein_chain_filter=None)
                    expanded_complex_keys = _expand_seed_residues(
                        complex_contact_keys,
                        complex_surface_ctx['all_residue_centers'],
                        allowed_chains={ch for ch, _ in complex_contact_keys},
                        radius=5.0,
                    )
                    clusters = blfd._site_clusters_3d_surface(
                        contact_res_keys=expanded_complex_keys,
                        all_residue_centers=complex_surface_ctx['all_residue_centers'],
                        surface_keys={k for k in complex_surface_ctx['surface_keys'] if k[0] in {ch for ch, _ in complex_contact_keys}},
                        link_cutoff=8.0,
                    )
                    clusters = _merge_tiny_clusters(
                        clusters,
                        complex_surface_ctx['all_residue_centers'],
                        min_cluster_size=2,
                        merge_cutoff=10.0,
                    )
                    clusters = _filter_complex_site_clusters(
                        clusters,
                        min_cluster_size=2,
                    )
                    for cidx, comp in enumerate(clusters, start=1):
                        mapped_comp = {full_mapping[k] for k in comp if k in full_mapping}
                        if not mapped_comp:
                            continue
                        allowed_patch_chains = {ch for ch, _ in mapped_comp}
                        site_specs.append(
                            {
                                'site_keys': mapped_comp,
                                'site_name': f"S{cidx}",
                                'site_origin': 'evidence_site',
                                'dna_chain_id': str(complex_sup.get('dna_chain_id', '')),
                                'site_cluster_index': int(cidx),
                                'feature_source': 'pure_protein',
                                'feature_fallback_used': 0,
                                'allowed_patch_chains': allowed_patch_chains,
                                'dna_length': int(r.get('dna_length', 0) or 0),
                                'complex_contact_residues': _stringify_residue_keys(set(comp)),
                                'pure_contact_residues': _stringify_residue_keys(set(mapped_comp)),
                            }
                        )
                elif branch == 'literature_af3':
                    complex_contact_keys = _parse_residue_keys(str(r.get('complex_contact_residues', '')))
                    site_chain_filter = {ch for ch, _ in complex_contact_keys}
                    fallback_ctx = _prepare_complex_protein_context(
                        complex_path=Path(str(r['complex_structure_path'])),
                        complex_id=str(r['complex_id']),
                        site_chain_filter=site_chain_filter,
                        esm_encoder=esm_encoder,
                        esm2_target_dim=int(args.esm2_target_dim),
                        seed=int(args.seed),
                        runtime_root=out_dir,
                        apbs_exe=str(args.apbs_exe),
                        strict_physics=bool(args.strict_physics),
                    )
                    complex_model = next(sm._load_structure(Path(str(r['complex_structure_path']))).get_models())
                    complex_surface_ctx = _build_complex_surface_context(complex_model, protein_chain_filter=set(site_chain_filter))
                    expanded_complex_keys = _expand_seed_residues(
                        complex_contact_keys,
                        complex_surface_ctx['all_residue_centers'],
                        allowed_chains=set(site_chain_filter),
                        radius=5.0,
                    )
                    clusters = blfd._site_clusters_3d_surface(
                        contact_res_keys=expanded_complex_keys,
                        all_residue_centers=complex_surface_ctx['all_residue_centers'],
                        surface_keys={k for k in complex_surface_ctx['surface_keys'] if k[0] in set(site_chain_filter)},
                        link_cutoff=8.0,
                    )
                    clusters = _merge_tiny_clusters(
                        clusters,
                        complex_surface_ctx['all_residue_centers'],
                        min_cluster_size=2,
                        merge_cutoff=10.0,
                    )
                    clusters = _filter_complex_site_clusters(
                        clusters,
                        min_cluster_size=2,
                    )
                    for cidx, comp in enumerate(clusters, start=1):
                        site_specs.append(
                            {
                                'site_keys': comp,
                                'site_name': f"S{cidx}",
                                'site_origin': 'evidence_site',
                                'dna_chain_id': str(complex_sup.get('dna_chain_id', '')),
                                'site_cluster_index': int(cidx),
                                'feature_source': 'complex_protein_fallback',
                                'feature_fallback_used': 1,
                                'allowed_patch_chains': set(site_chain_filter),
                                'dna_length': int(r.get('dna_length', 0) or 0),
                                'complex_contact_residues': str(r.get('complex_contact_residues', '') or ''),
                                'pure_contact_residues': _stringify_residue_keys(set(comp)),
                                'use_ctx': fallback_ctx,
                            }
                        )
                    if site_specs:
                        _log(f"[FALLBACK] record={record_id} source=complex_protein", args.verbose)

            if not site_specs:
                _log(f"ERROR !! graph record={record_id} err=no_site_specs", args.verbose)
                errors.append({'record_id': record_id, 'stage': 'graph', 'error': 'no_site_specs'})
                group_err += 1
                continue

            for spec in site_specs:
                use_ctx = spec.pop('use_ctx', ctx)
                feature_source = spec['feature_source']
                feature_fallback_used = int(spec['feature_fallback_used'])
                site_name = str(spec['site_name'])
                sample_id = _sanitize_sample_id(f"{record_id}__{site_name}")
                active_complex_sup = complex_sup
                if branch == 'rcsb_real':
                    spec_sup_key = (
                        complex_key,
                        str(spec.get('dna_chain_id', '') or ''),
                        str(spec.get('complex_contact_residues', '') or ''),
                    )
                    try:
                        if spec_sup_key not in processed_complex_supervision:
                            processed_complex_supervision[spec_sup_key] = _prepare_complex_supervision(
                                complex_path=Path(str(r['complex_structure_path'])),
                                complex_contact_keys=_parse_residue_keys(str(spec.get('complex_contact_residues', '') or '')),
                                dna_proximity_k=12,
                                target_dna_chain_id=str(spec.get('dna_chain_id', '') or '') or None,
                            )
                        active_complex_sup = processed_complex_supervision[spec_sup_key]
                    except Exception as e:
                        _log(f"ERROR !! graph record={record_id} site={site_name} err={e}", args.verbose)
                        errors.append({'record_id': record_id, 'stage': 'graph', 'error': str(e), 'site_name': site_name})
                        group_err += 1
                        continue
                try:
                    built = _build_graph_from_site(
                        use_ctx,
                        set(spec['site_keys']),
                        site_name=site_name,
                        dna_length=int(spec['dna_length']),
                        complex_sup=active_complex_sup,
                        allowed_patch_chains=set(spec['allowed_patch_chains']) if spec.get('allowed_patch_chains') is not None else None,
                    )
                    if built is None and branch == 'literature_af3' and feature_fallback_used == 0:
                        built = _build_with_complex_fallback(
                            row=r.to_dict(),
                            esm_encoder=esm_encoder,
                            esm2_target_dim=int(args.esm2_target_dim),
                            seed=int(args.seed),
                            out_dir=out_dir,
                            apbs_exe=str(args.apbs_exe),
                            strict_physics=bool(args.strict_physics),
                            complex_sup=active_complex_sup,
                        )
                        feature_source = 'complex_protein_fallback'
                        feature_fallback_used = 1
                        _log(f"[FALLBACK] record={record_id} retry_on=empty_site_graph", args.verbose)
                except Exception as e:
                    msg = str(e)
                    if branch == 'literature_af3' and feature_fallback_used == 0 and (msg.startswith('missing_physics:') or msg == 'empty_site_graph'):
                        try:
                            built = _build_with_complex_fallback(
                                row=r.to_dict(),
                                esm_encoder=esm_encoder,
                                esm2_target_dim=int(args.esm2_target_dim),
                                seed=int(args.seed),
                                out_dir=out_dir,
                                apbs_exe=str(args.apbs_exe),
                                strict_physics=bool(args.strict_physics),
                                complex_sup=active_complex_sup,
                            )
                            feature_source = 'complex_protein_fallback'
                            feature_fallback_used = 1
                            _log(f"[FALLBACK] record={record_id} retry_on={msg}", args.verbose)
                        except Exception as e2:
                            _log(f"ERROR !! graph record={record_id} site={site_name} err={e2}", args.verbose)
                            errors.append({'record_id': record_id, 'stage': 'graph', 'error': str(e2), 'site_name': site_name})
                            group_err += 1
                            continue
                    else:
                        _log(f"ERROR !! graph record={record_id} site={site_name} err={e}", args.verbose)
                        errors.append({'record_id': record_id, 'stage': 'graph', 'error': str(e), 'site_name': site_name})
                        group_err += 1
                        continue

                if built is None:
                    _log(f"ERROR !! graph record={record_id} site={site_name} err=empty_site_graph", args.verbose)
                    errors.append({'record_id': record_id, 'stage': 'graph', 'error': 'empty_site_graph', 'site_name': site_name})
                    group_err += 1
                    continue

                iface_n = int(built['meta'].get('interface_residue_count', 0) or 0)
                patch_n = int(built['meta'].get('patch_node_count', 0) or 0)
                if not _keep_site_for_training(branch, iface_n, patch_n):
                    errors.append(
                        {
                            'record_id': record_id,
                            'stage': 'filter',
                            'error': f'site_filtered:iface={iface_n}:patch={patch_n}',
                            'site_name': site_name,
                        }
                    )
                    continue

                graph_path = graphs_dir / f'{sample_id}.pt'
                torch.save(built['graph'], graph_path)
                row = r.to_dict()
                row.update(built['meta'])
                row['parent_record_id'] = record_id
                row['record_id'] = f"{record_id}::{site_name}"
                row['sample_id'] = sample_id
                row['graph_path'] = str(graph_path.resolve())
                row['site_origin'] = str(spec['site_origin'])
                row['site_id'] = str(spec.get('site_id', site_name))
                row['site_cluster_index'] = int(spec['site_cluster_index'])
                row['dna_chain_id'] = str(spec['dna_chain_id'])
                row['is_blind_hotspot'] = 0
                row['feature_source'] = feature_source
                row['feature_fallback_used'] = int(feature_fallback_used)
                row['complex_contact_residues'] = str(spec['complex_contact_residues'])
                row['pure_contact_residues'] = str(spec['pure_contact_residues'])
                rows.append(row)
                group_ok += 1
                built_any = True

            if not built_any:
                group_err += 1

        if bool(args.enable_hotspot) and not bool(args.no_hotspot):
            for idx, region in enumerate(ctx.get('adsorption_regions', [])[: max(0, int(args.hotspot_topk))], start=1):
                sample_id = _sanitize_sample_id(f'BH::{pure_id}::{idx}')
                try:
                    built = _build_graph_from_site(ctx, set(region.get('region_keys', set())), site_name=f'BH{idx}', dna_length=0)
                except Exception as e:
                    errors.append({'record_id': f'BH::{pure_id}::{idx}', 'stage': 'hotspot', 'error': str(e)})
                    continue
                if built is None:
                    continue
                graph_path = graphs_dir / f'{sample_id}.pt'
                torch.save(built['graph'], graph_path)
                base = grp.iloc[0].to_dict()
                base.update(built['meta'])
                base['record_id'] = f'BH::{pure_id}::{idx}'
                base['sample_id'] = sample_id
                base['graph_path'] = str(graph_path.resolve())
                base['site_origin'] = 'adsorption_surface'
                base['is_blind_hotspot'] = 1
                base['aptamer_sequence'] = ''
                base['aptamer_sequence_raw'] = ''
                base['aptamer_sequence_model'] = ''
                base['enable_sequence_loss'] = 0
                base['has_clean_dna_sequence_supervision'] = 0
                base['has_kd_supervision'] = 0
                base['kd_nm'] = np.nan
                base['dna_length'] = 0
                base['mapping_status'] = 'hotspot'
                base['pure_contact_residues'] = ';'.join(f'{ch}:{rs}' for ch, rs in sorted(region.get('region_keys', set())))
                base['adsorption_seed_score'] = float(region.get('seed_score', 0.0))
                rows.append(base)
        _log(
            f"==== Finish Protein {pure_id}: ok={group_ok} err={group_err} total_graphs={len(rows)} total_errors={len(errors)} ====",
            args.verbose,
        )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df = out_df.sort_values(['is_blind_hotspot', 'branch', 'pure_protein_id', 'sample_id']).reset_index(drop=True)
    out_df.to_csv(out_dir / 'metadata.csv', index=False, encoding='utf-8-sig')
    out_df.to_parquet(out_dir / 'metadata.parquet', index=False)
    pos_df = out_df[out_df.get('is_blind_hotspot', 0).astype(int) == 0].copy() if not out_df.empty else out_df.copy()
    pos_df.to_parquet(out_dir / 'positive_samples.parquet', index=False)
    if errors:
        pd.DataFrame(errors).to_csv(out_dir / 'errors.csv', index=False, encoding='utf-8-sig')
    report = {
        'input_rows': int(len(df)),
        'output_rows': int(len(out_df)),
        'positive_rows': int(len(pos_df)),
        'graph_files': int(len(list(graphs_dir.glob('*.pt')))),
        'error_rows': int(len(errors)),
        'strict_physics': bool(args.strict_physics),
        'enable_hotspot': bool(args.enable_hotspot),
        'output_dir': str(out_dir),
    }
    (out_dir / 'processing_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    _log("==== Finish Finetune Graph Build ====", args.verbose)
    _log(f"[OK] rows={report['output_rows']} graphs={report['graph_files']} errors={report['error_rows']} output={out_dir}", args.verbose)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
