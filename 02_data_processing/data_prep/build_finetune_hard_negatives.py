from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

try:
    from scripts.data_prep import build_finetune_feature_dataset as bffd
    from scripts.data_prep import build_finetune_site_mapping as sm
except ModuleNotFoundError:  # Direct execution from scripts/data_prep.
    import build_finetune_feature_dataset as bffd
    import build_finetune_site_mapping as sm


def _log(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(msg, flush=True)


def _parse_residue_keys(text: str) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    if not text or str(text).lower() == 'nan':
        return out
    for item in str(text).split(';'):
        item = item.strip()
        if not item or ':' not in item:
            continue
        ch, rs = item.split(':', 1)
        try:
            out.add((str(ch).strip(), int(str(rs).strip())))
        except Exception:
            continue
    return out


def _stringify(keys: set[tuple[str, int]]) -> str:
    return ';'.join(f'{ch}:{rs}' for ch, rs in sorted(keys))


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b) / max(1, len(a | b)))


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        if np.isnan(x) or np.isinf(x):
            return float(default)
        return x
    except Exception:
        return float(default)


def _bounded_rel_diff(a: float, b: float) -> float:
    denom = max(1.0, abs(a), abs(b))
    return min(1.0, abs(a - b) / denom)


def _same_site_similarity(anchor_row: dict[str, Any], cand_row: dict[str, Any]) -> float:
    """Similarity score for cross-aptamer, same-complex site confusion.

    Higher means the negative site looks more like the anchor's true site and is
    therefore a harder negative. This is intentionally different from adsorption
    negatives where geometric overlap is a useful proxy.
    """
    iface_anchor = _safe_float(anchor_row.get("interface_residue_count", 0.0))
    iface_cand = _safe_float(cand_row.get("interface_residue_count", 0.0))
    patch_anchor = _safe_float(anchor_row.get("patch_node_count", 0.0))
    patch_cand = _safe_float(cand_row.get("patch_node_count", 0.0))
    pos_patch_anchor = _safe_float(anchor_row.get("positive_patch_score", 0.0))
    pos_patch_cand = _safe_float(cand_row.get("positive_patch_score", 0.0))
    motif_anchor = _safe_float(anchor_row.get("na_binding_motif_proxy", 0.0))
    motif_cand = _safe_float(cand_row.get("na_binding_motif_proxy", 0.0))
    hydro_anchor = _safe_float(anchor_row.get("hydrophobic_patch_score", 0.0))
    hydro_cand = _safe_float(cand_row.get("hydrophobic_patch_score", 0.0))
    flat_anchor = _safe_float(anchor_row.get("site_flatness_pca", 0.0))
    flat_cand = _safe_float(cand_row.get("site_flatness_pca", 0.0))

    iface_sim = 1.0 - _bounded_rel_diff(iface_anchor, iface_cand)
    patch_sim = 1.0 - _bounded_rel_diff(patch_anchor, patch_cand)
    pos_patch_sim = 1.0 - min(1.0, abs(pos_patch_anchor - pos_patch_cand))
    motif_sim = 1.0 - min(1.0, abs(motif_anchor - motif_cand))
    hydro_sim = 1.0 - min(1.0, abs(hydro_anchor - hydro_cand))
    flat_sim = 1.0 - min(1.0, abs(flat_anchor - flat_cand) / max(1.0, abs(flat_anchor), abs(flat_cand)))

    sim = (
        0.28 * iface_sim
        + 0.22 * patch_sim
        + 0.20 * pos_patch_sim
        + 0.15 * motif_sim
        + 0.10 * hydro_sim
        + 0.05 * flat_sim
    )
    return float(np.clip(sim, 0.0, 1.0))


def _build_positive_site_lookup(df: pd.DataFrame) -> dict[tuple[str, str], set[str]]:
    lookup: dict[tuple[str, str], set[str]] = {}
    required = {"pure_protein_id", "aptamer_sequence_model", "site_id"}
    if not required.issubset(df.columns):
        return lookup
    tmp = df.loc[:, ["pure_protein_id", "aptamer_sequence_model", "site_id"]].copy()
    tmp["pure_protein_id"] = tmp["pure_protein_id"].astype(str)
    tmp["aptamer_sequence_model"] = tmp["aptamer_sequence_model"].astype(str)
    tmp["site_id"] = tmp["site_id"].astype(str)
    tmp = tmp[(tmp["aptamer_sequence_model"] != "") & (tmp["site_id"] != "")]
    for (protein_id, aptamer_seq), sub in tmp.groupby(["pure_protein_id", "aptamer_sequence_model"], dropna=False):
        lookup[(str(protein_id), str(aptamer_seq))] = set(sub["site_id"].astype(str).tolist())
    return lookup


def _graph_sample_id(anchor_sample_id: str, suffix: str) -> str:
    return bffd._sanitize_sample_id(f'{anchor_sample_id}__{suffix}')


def _save_negative_graph(
    graphs_dir: Path,
    protein_ctx_cache: dict[str, Any],
    row: dict[str, Any],
    site_keys: set[tuple[str, int]],
    sample_id: str,
    strict_physics: bool,
    apbs_exe: str,
    esm_backend: str,
    esm_model_name: str,
    esm_device: str,
    esm2_target_dim: int,
    seed: int,
    complex_sup: dict[str, Any] | None,
) -> dict[str, Any] | None:
    graph_path = graphs_dir / f'{sample_id}.pt'
    if graph_path.exists():
        # assume prior successful write
        return {'sample_id': sample_id, 'graph_path': str(graph_path.resolve())}

    cache_key = str(row['pure_protein_path'])
    ctx = protein_ctx_cache.get(cache_key)
    if ctx is None:
        esm_encoder = None
        if esm_backend == 'fair_esm':
            esm_encoder = bffd.blfd._FairESMEncoder(model_name=esm_model_name, device=esm_device)
        elif esm_backend == 'transformers':
            esm_encoder = bffd.blfd._ESM2Encoder(model_name=esm_model_name, device=esm_device)
        ctx = bffd._prepare_protein_context(
            pure_path=Path(str(row['pure_protein_path'])),
            pure_protein_id=str(row['pure_protein_id']),
            esm_encoder=esm_encoder,
            esm2_target_dim=int(esm2_target_dim),
            seed=int(seed),
            runtime_root=graphs_dir.parent,
            apbs_exe=str(apbs_exe),
            strict_physics=bool(strict_physics),
        )
        protein_ctx_cache[cache_key] = ctx

    built = bffd._build_graph_from_site(
        ctx,
        set(site_keys),
        site_name='NEG',
        dna_length=int(row.get('dna_length', 0) or 0),
        complex_sup=complex_sup,
        allowed_patch_chains={ch for ch, _ in site_keys},
    )
    if built is None:
        return None
    built['meta']['feature_source'] = 'pure_protein'
    built['meta']['feature_fallback_used'] = 0
    torch.save(built['graph'], graph_path)
    meta = built['meta'].copy()
    meta['sample_id'] = sample_id
    meta['graph_path'] = str(graph_path.resolve())
    meta['pure_contact_residues'] = _stringify(set(site_keys))
    return meta


def _pick_adsorption_candidates(anchor: dict[str, Any], ctx: dict[str, Any], max_site_overlap: float, topk_try: int = 12) -> list[dict[str, Any]]:
    aset = _parse_residue_keys(str(anchor.get('pure_contact_residues', '')))
    target_iface_n = int(anchor.get('interface_residue_count', max(1, len(aset))) or max(1, len(aset)))
    target_patch_n = int(anchor.get('patch_node_count', 0) or 0)
    regs = []
    for region in ctx.get('adsorption_regions', []):
        rkeys = set(region.get('region_keys', set()))
        if not rkeys:
            continue
        ov = _jaccard(aset, rkeys)
        if ov > float(max_site_overlap):
            continue
        size_diff = abs(len(rkeys) - target_iface_n)
        regs.append({
            'region_keys': rkeys,
            'seed_score': float(region.get('seed_score', 0.0)),
            'overlap': ov,
            'size_diff': size_diff,
            'target_patch_n': target_patch_n,
        })
    regs.sort(key=lambda x: (x['size_diff'], -x['seed_score'], x['overlap']))
    return regs[: max(1, int(topk_try))]


def main() -> None:
    ap = argparse.ArgumentParser(description='Build finetune hard negatives aligned to evidence-level finetune graphs.')
    ap.add_argument('--feature_dir', default='03_training_data/finetune')
    ap.add_argument('--output_dir', default='03_training_data/finetune/negatives')
    ap.add_argument('--min_neg_per_anchor', type=int, default=5)
    ap.add_argument('--max_neg_per_anchor', type=int, default=6)
    ap.add_argument('--max_adsorption_per_anchor', type=int, default=3)
    ap.add_argument('--max_same_site_per_anchor', type=int, default=2)
    ap.add_argument('--min_same_site_similarity', type=float, default=0.35)
    ap.add_argument('--max_site_overlap', type=float, default=0.6)
    ap.add_argument('--esm_backend', default='fair_esm', choices=['fair_esm', 'transformers'])
    ap.add_argument('--esm_model_name', default='esm2_t30_150M_UR50D')
    ap.add_argument('--esm_device', default='cpu')
    ap.add_argument('--esm2_target_dim', type=int, default=64)
    ap.add_argument('--strict_physics', action='store_true', default=True)
    ap.add_argument('--apbs_exe', default=str(Path(__file__).resolve().parents[2] / "third_party/APBS-3.0.0_Windows/bin/apbs.exe"))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--quiet', dest='verbose', action='store_false')
    ap.set_defaults(verbose=True)
    args = ap.parse_args()

    feature_dir = Path(args.feature_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir = feature_dir / 'graphs'
    df = pd.read_parquet(feature_dir / 'metadata.parquet').copy()
    if 'is_blind_hotspot' not in df.columns:
        df['is_blind_hotspot'] = 0
    df = df[df['is_blind_hotspot'].astype(int) == 0].copy()
    df['residue_set'] = df['pure_contact_residues'].apply(_parse_residue_keys)
    anchors = df[df['branch'].astype(str) == 'rcsb_real'].copy().reset_index(drop=True)
    positive_sites = _build_positive_site_lookup(df)

    _log('==== Start Finetune Hard Negatives ====', args.verbose)
    _log(f"[INIT] anchors={len(anchors)} feature_dir={feature_dir}", args.verbose)

    rows = []
    pair_rows = []
    neg_meta_rows = []
    errors = []
    filtered_same_site_conflicts = 0
    protein_ctx_cache: dict[str, Any] = {}
    for idx, (_, anchor) in enumerate(anchors.iterrows(), start=1):
        anchor_dict = anchor.to_dict()
        anchor_id = str(anchor['sample_id'])
        aset = anchor['residue_set']
        complex_id = str(anchor['complex_id'])
        protein_id = str(anchor['pure_protein_id'])
        anchor_seq = str(anchor.get('aptamer_sequence_model', '') or '')
        anchor_site_id = str(anchor.get('site_id', '') or '')
        anchor_positive_sites = positive_sites.get((protein_id, anchor_seq), set())
        anchor_dna_chain = str(anchor.get('dna_chain_id', '') or '')
        _log(f"[1] anchor {idx}/{len(anchors)} {anchor_id} complex={complex_id}", args.verbose)

        candidates = []
        pair_pool = anchors[
            (anchors['complex_id'].astype(str) == complex_id)
            & (anchors['sample_id'].astype(str) != anchor_id)
            & (anchors['dna_chain_id'].astype(str) != anchor_dna_chain)
        ].copy()
        if not pair_pool.empty:
            pair_pool["candidate_site_id"] = pair_pool["site_id"].astype(str)
            pair_pool["candidate_aptamer_sequence"] = pair_pool["aptamer_sequence_model"].astype(str)
            valid_same_site_mask = (
                (pair_pool["candidate_site_id"] != "")
                & (pair_pool["candidate_aptamer_sequence"] != "")
                & (pair_pool["candidate_aptamer_sequence"] != anchor_seq)
                & (~pair_pool["candidate_site_id"].isin(anchor_positive_sites))
            )
            filtered_same_site_conflicts += int((~valid_same_site_mask).sum())
            pair_pool = pair_pool[valid_same_site_mask].copy()
            if not pair_pool.empty:
                pair_pool["same_site_similarity"] = pair_pool.apply(
                    lambda r: _same_site_similarity(anchor_dict, r.to_dict()),
                    axis=1,
                )
                pair_pool = pair_pool[
                    pair_pool["same_site_similarity"] >= float(args.min_same_site_similarity)
                ].copy()
                pair_pool["iface_diff"] = (
                    pair_pool["interface_residue_count"].fillna(0).astype(float)
                    - _safe_float(anchor_dict.get("interface_residue_count", 0.0))
                ).abs()
                pair_pool["patch_diff"] = (
                    pair_pool["patch_node_count"].fillna(0).astype(float)
                    - _safe_float(anchor_dict.get("patch_node_count", 0.0))
                ).abs()
                pair_pool = pair_pool.sort_values(
                    ["same_site_similarity", "iface_diff", "patch_diff", "sample_id"],
                    ascending=[False, True, True, True],
                ).head(max(1, int(args.max_same_site_per_anchor))).reset_index(drop=True)
            for _, neg_row in pair_pool.iterrows():
                if len(candidates) >= int(args.max_neg_per_anchor):
                    break
                sample_id = str(neg_row['sample_id'])
                if any(c['negative_sample_id'] == sample_id for c in candidates):
                    continue
                sim = float(neg_row['same_site_similarity'])
                candidates.append({
                    'negative_sample_id': sample_id,
                    'hard_negative_type': 'same_pdb_other_dna_site',
                    'score_overlap_soft': 0.0,
                    'negative_binding_score': float(sim),
                    'negative_site_id': str(neg_row.get('site_id', '') or ''),
                    'negative_source_aptamer_sequence': str(neg_row.get('aptamer_sequence_model', '') or ''),
                })

        if len(candidates) < int(args.min_neg_per_anchor):
            try:
                cache_key = str(anchor_dict['pure_protein_path'])
                if cache_key not in protein_ctx_cache:
                    meta_tmp = _save_negative_graph(
                        graphs_dir=graphs_dir,
                        protein_ctx_cache=protein_ctx_cache,
                        row=anchor_dict,
                        site_keys=aset,
                        sample_id='__probe__should_not_exist__',
                        strict_physics=bool(args.strict_physics),
                        apbs_exe=str(args.apbs_exe),
                        esm_backend=str(args.esm_backend),
                        esm_model_name=str(args.esm_model_name),
                        esm_device=str(args.esm_device),
                        esm2_target_dim=int(args.esm2_target_dim),
                        seed=int(args.seed),
                        complex_sup=None,
                    )
                    probe = graphs_dir / '__probe__should_not_exist__.pt'
                    if probe.exists():
                        probe.unlink()
                ctx = protein_ctx_cache[cache_key]
                adsorption_cands = _pick_adsorption_candidates(anchor_dict, ctx, float(args.max_site_overlap), topk_try=12)
                ranked_ads = []
                for aidx, region in enumerate(adsorption_cands, start=1):
                    sample_id = _graph_sample_id(anchor_id, f'ADS_{aidx}')
                    meta_neg = _save_negative_graph(
                        graphs_dir=graphs_dir,
                        protein_ctx_cache=protein_ctx_cache,
                        row=anchor_dict,
                        site_keys=set(region['region_keys']),
                        sample_id=sample_id,
                        strict_physics=bool(args.strict_physics),
                        apbs_exe=str(args.apbs_exe),
                        esm_backend=str(args.esm_backend),
                        esm_model_name=str(args.esm_model_name),
                        esm_device=str(args.esm_device),
                        esm2_target_dim=int(args.esm2_target_dim),
                        seed=int(args.seed),
                        complex_sup=None,
                    )
                    if meta_neg is None:
                        continue
                    patch_diff = abs(int(meta_neg.get('patch_node_count', 0) or 0) - int(anchor_dict.get('patch_node_count', 0) or 0))
                    iface_diff = abs(int(meta_neg.get('interface_residue_count', 0) or 0) - int(anchor_dict.get('interface_residue_count', 0) or 0))
                    ranked_ads.append((patch_diff, iface_diff, -float(region['seed_score']), region, meta_neg, sample_id))
                ranked_ads.sort(key=lambda x: (x[0], x[1], x[2]))
                ads_added = 0
                for _, _, _, region, meta_neg, sample_id in ranked_ads:
                    if len(candidates) >= int(args.max_neg_per_anchor):
                        break
                    if ads_added >= int(args.max_adsorption_per_anchor):
                        break
                    if any(c['negative_sample_id'] == sample_id for c in candidates):
                        continue
                    ov = _jaccard(aset, set(region['region_keys']))
                    score = max(0.2, 0.75 - 0.25 * ov)
                    meta_neg.update({
                        'record_id': f'{anchor_dict["record_id"]}::NEGADS::{sample_id}',
                        'branch': 'rcsb_real',
                        'pure_protein_id': anchor_dict['pure_protein_id'],
                        'negative_origin': 'same_pdb_adsorption_site',
                        'is_blind_hotspot': 1,
                        'dna_chain_id': '',
                    })
                    neg_meta_rows.append(meta_neg)
                    candidates.append({
                        'negative_sample_id': sample_id,
                        'hard_negative_type': 'adsorption_surface',
                        'score_overlap_soft': float(ov),
                        'negative_binding_score': float(score),
                        'negative_site_id': '',
                        'negative_source_aptamer_sequence': '',
                    })
                    ads_added += 1
            except Exception as e:
                errors.append({'anchor_sample_id': anchor_id, 'stage': 'adsorption', 'error': str(e)})

        candidates.sort(key=lambda x: (x['negative_binding_score'], -x['score_overlap_soft']), reverse=True)
        candidates = candidates[: max(0, int(args.max_neg_per_anchor))]
        neg_ids = [c['negative_sample_id'] for c in candidates]
        rows.append({
            'sample_id': anchor_id,
            'record_id': str(anchor['record_id']),
            'complex_id': complex_id,
            'pure_protein_id': str(anchor['pure_protein_id']),
            'negative_sample_ids': neg_ids,
            'num_negatives': len(neg_ids),
        })
        for c in candidates:
            pair_rows.append({
                'anchor_sample_id': anchor_id,
                'anchor_record_id': str(anchor['record_id']),
                'complex_id': complex_id,
                'pure_protein_id': str(anchor['pure_protein_id']),
                'negative_sample_id': c['negative_sample_id'],
                'negative_binding_score': c['negative_binding_score'],
                'score_overlap_soft': c['score_overlap_soft'],
                'hard_negative_type': c['hard_negative_type'],
                'pair_key_sequence': str(anchor.get('aptamer_sequence_model', '') or ''),
                'anchor_site_id': anchor_site_id,
                'negative_site_id': str(c.get('negative_site_id', '') or ''),
                'negative_source_aptamer_sequence': str(c.get('negative_source_aptamer_sequence', '') or ''),
                'enable_sequence_loss': int(anchor.get('enable_sequence_loss', 0)),
                'has_contrastive_supervision': int(anchor.get('has_contrastive_supervision', 0)),
            })

    df_anchor = pd.DataFrame(rows)
    df_pairs = pd.DataFrame(pair_rows)
    df_neg_meta = pd.DataFrame(neg_meta_rows).drop_duplicates(subset=['sample_id'], keep='first') if neg_meta_rows else pd.DataFrame()
    df_anchor.to_parquet(output_dir / 'pairs.parquet', index=False)
    df_pairs.to_parquet(output_dir / 'hard_negative_pairs.parquet', index=False)
    if not df_neg_meta.empty:
        df_neg_meta.to_parquet(output_dir / 'negative_samples.parquet', index=False)
    if errors:
        pd.DataFrame(errors).to_csv(output_dir / 'errors.csv', index=False, encoding='utf-8-sig')
    report = {
        'anchors_total': int(len(anchors)),
        'anchors_with_negatives': int((df_anchor['num_negatives'] > 0).sum()) if not df_anchor.empty else 0,
        'pairs_total': int(len(df_pairs)),
        'negative_graphs_total': int(len(df_neg_meta)) if not df_neg_meta.empty else 0,
        'hard_negative_type_counts': df_pairs['hard_negative_type'].value_counts().to_dict() if not df_pairs.empty else {},
        'filtered_same_site_conflicts': int(filtered_same_site_conflicts),
        'errors_total': int(len(errors)),
        'output_dir': str(output_dir),
    }
    (output_dir / 'hard_negative_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    _log('==== Finish Finetune Hard Negatives ====', args.verbose)
    _log(f"[OK] anchors={report['anchors_total']} with_neg={report['anchors_with_negatives']} pairs={report['pairs_total']} neg_graphs={report['negative_graphs_total']} errors={report['errors_total']}", args.verbose)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
