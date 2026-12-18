"""Figure 2 pipeline: multi-factor residue ablation.

對應 `xai_agent_task_spec.md` 圖 2：
1. Teacher-force ground-truth aptamer，取得完整 protein site 條件下的
   base probability tensor [L_dna, 4]。
2. 逐一 zero-out site token embedding [1, N_site, H] 的單一殘基位置。
3. 記錄 |Delta P| impact，並結合 x_lock 理化特徵與 contact geometry。
4. 輸出統計表與集中式 renderer 產生 Panel A/B/C。
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from scripts.modeling.data.generator_data import clean_dna_sequence
from scripts.modeling.inference.generator_inference import AptamerGenerator
from scripts.xai.common import AA_NAMES, load_xai_sample_rows
from scripts.xai.visualization.ablation import classify_residue, render_ablation_figures

logger = logging.getLogger(__name__)

ABLATION_FEATURES = [
    "charge",
    "sasa",
    "surface_exposure",
    "pocketness",
    "curvature",
    "hydrophobicity",
    "h_bond_donor",
    "min_dist_to_contact",
]

MAX_CONTACT_RESIDUE_DNA_MEDIAN_DISTANCE_A = 20.0


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def _load_graph(path: str | Path) -> dict:
    graph = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(graph, dict):
        raise TypeError(f"Expected graph dict, got {type(graph)!r} from {path}")
    return graph


def _feature_value(x_lock: torch.Tensor, r_idx: int, col: int) -> float:
    if x_lock.ndim != 2 or r_idx >= x_lock.size(0) or col >= x_lock.size(1):
        return float("nan")
    return float(x_lock[r_idx, col].item())


def _aa_name_from_xlock(x_lock: torch.Tensor, r_idx: int) -> str:
    """Decode x_lock[0:20] amino-acid one-hot into a residue name."""
    if x_lock.ndim != 2 or r_idx >= x_lock.size(0) or x_lock.size(1) < 20:
        return "UNK"
    aa_onehot = x_lock[r_idx, :20].detach().cpu()
    aa_idx = int(torch.argmax(aa_onehot).item()) if float(aa_onehot.sum().item()) > 0 else -1
    return AA_NAMES[aa_idx] if 0 <= aa_idx < len(AA_NAMES) else "UNK"


def _contact_distance(graph: dict, r_idx: int) -> tuple[float, bool]:
    """Return true min residue-to-DNA distance and contact membership.

    `node_min_contact_dist` is a graph-construction helper that sets contact
    residues to exactly 0.0. For XAI we want a geometric distance, so compute
    from residue coordinates to DNA coordinates directly.
    """
    x_lock = graph.get("x_lock", graph.get("x"))
    n_nodes = int(x_lock.shape[0])
    contact_mask_t = graph.get("node_contact_mask", torch.zeros(n_nodes, dtype=torch.float32))
    contact_mask = contact_mask_t.detach().cpu().numpy().astype(bool)
    is_contact = bool(contact_mask[r_idx]) if r_idx < len(contact_mask) else False

    if "pos" not in graph:
        return float("nan"), is_contact

    pos = graph["pos"].detach().cpu().numpy()
    node_pos = pos[r_idx]

    dna_pos = None
    if "dna_backbone_pos" in graph:
        candidate = graph["dna_backbone_pos"].detach().cpu().numpy()
        if candidate.ndim == 2 and candidate.shape[0] > 0:
            dna_pos = candidate
    if dna_pos is None and "dna_base_centroid" in graph:
        candidate = graph["dna_base_centroid"].detach().cpu().numpy()
        if candidate.ndim == 2 and candidate.shape[0] > 0:
            if "dna_base_valid_mask" in graph:
                valid = graph["dna_base_valid_mask"].detach().cpu().numpy().astype(bool)
                candidate = candidate[valid[: candidate.shape[0]]]
            if candidate.shape[0] > 0:
                dna_pos = candidate

    if dna_pos is None:
        return float("nan"), is_contact

    if contact_mask.any():
        contact_pos = pos[contact_mask]
        contact_dists = np.linalg.norm(contact_pos[:, None, :] - dna_pos[None, :, :], axis=2).min(axis=1)
        if not np.isfinite(contact_dists).any() or float(np.nanmedian(contact_dists)) > MAX_CONTACT_RESIDUE_DNA_MEDIAN_DISTANCE_A:
            return float("nan"), is_contact

    dists = np.linalg.norm(dna_pos - node_pos, axis=1)
    return float(np.min(dists)), is_contact


def compute_ablation_correlations(ablation_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Spearman correlations for Panel B."""
    df_clean = ablation_df.dropna(subset=["min_dist_to_contact", "max_delta"]).copy()
    rows: dict[str, dict] = {}
    for feat in ABLATION_FEATURES:
        if feat not in df_clean.columns:
            continue
        x = pd.to_numeric(df_clean[feat], errors="coerce")
        y = pd.to_numeric(df_clean["max_delta"], errors="coerce")
        valid = x.notna() & y.notna()
        method = "pandas_rank_corr"
        rho = float(x[valid].rank().corr(y[valid].rank())) if valid.sum() > 1 else float("nan")
        p_value = float("nan")
        try:
            from scipy.stats import spearmanr  # type: ignore

            rho, p_value = spearmanr(x[valid], y[valid])
            rho = float(rho)
            p_value = float(p_value)
            method = "scipy.stats.spearmanr"
        except Exception:
            pass
        rows[feat] = {"spearman_r": rho, "p_value": p_value, "method": method, "n": int(valid.sum())}
    return pd.DataFrame(rows).T.sort_values("spearman_r", key=lambda s: s.abs(), ascending=False)


def write_regression_summary(ablation_df: pd.DataFrame, output_path: str | Path) -> None:
    """Optional statsmodels OLS summary for multi-factor audit."""
    output_path = Path(output_path)
    df_clean = ablation_df.dropna(subset=["min_dist_to_contact", "max_delta"]).copy()
    formula = "max_delta ~ charge + sasa + pocketness + curvature + min_dist_to_contact + hydrophobicity"
    try:
        import statsmodels.formula.api as smf  # type: ignore

        model = smf.ols(formula, data=df_clean).fit()
        text = model.summary().as_text()
    except Exception as exc:
        text = (
            "statsmodels OLS unavailable; regression summary was not computed.\n"
            f"formula: {formula}\n"
            f"reason: {exc}\n"
        )
    output_path.write_text(text, encoding="utf-8")


def run_residue_ablation(
    generator_ckpt: str | Path,
    scorer_ckpt: str | Path,
    metadata_path: str | Path | None = None,
    output_dir: str | Path = "06_inference/outputs/xai",
    n_samples: int = 100,
    seed: int = 42,
    device: str = "auto",
    min_seq_len: int = 5,
) -> dict:
    """Execute Figure 2 end to end."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(device)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    samples = load_xai_sample_rows(metadata_path, n_samples=n_samples, seed=seed)
    samples.to_csv(out_dir / "fig2_samples.csv", index=False, encoding="utf-8-sig")
    logger.info("Selected %d samples for Figure 2", len(samples))

    generator = AptamerGenerator(generator_ckpt, scorer_checkpoint_path=scorer_ckpt, device=device)
    records: list[dict] = []

    for _, row in tqdm(samples.iterrows(), total=len(samples), desc="fig2 ablation"):
        sample_id = str(row.get("sample_id", row.get("record_id", "")))
        ans_seq = clean_dna_sequence(str(row["aptamer_sequence_model"]))
        if len(ans_seq) < int(min_seq_len):
            continue
        try:
            graph = _load_graph(row["graph_path"])
            site_emb_full, site_mask = generator.encode_site(graph, return_mask=True)
            if site_emb_full.ndim != 3:
                logger.warning("Skipping %s: residue ablation requires multi-token site_emb, got shape %s", sample_id, tuple(site_emb_full.shape))
                continue
            probs_full = generator.teacher_forced_probs(site_emb_full, ans_seq, site_mask=site_mask)
            if probs_full.numel() == 0:
                continue

            x_lock = graph.get("x_lock", graph.get("x")).detach().cpu().float()
            valid_n = int(site_mask[0].sum().item()) if site_mask is not None else int(site_emb_full.size(1))
            n_res = min(valid_n, int(x_lock.size(0)), int(site_emb_full.size(1)))
            for r_idx in range(n_res):
                site_emb_masked = site_emb_full.clone()
                site_emb_masked[:, r_idx, :] = 0.0
                probs_masked = generator.teacher_forced_probs(site_emb_masked, ans_seq, site_mask=site_mask)
                delta_prob = (probs_full - probs_masked).abs()
                max_delta = float(delta_prob.max().item())
                mean_delta = float(delta_prob.mean().item())
                per_pos_max = delta_prob.max(dim=1).values
                max_pos = int(per_pos_max.argmax().item())
                max_base = int(delta_prob[max_pos].argmax().item())
                min_dist, is_contact = _contact_distance(graph, r_idx)
                aa_name = _aa_name_from_xlock(x_lock, r_idx)

                records.append(
                    {
                        "sample_id": sample_id,
                        "record_id": str(row.get("record_id", "")),
                        "residue_idx": int(r_idx),
                        "aa_name": aa_name,
                        "residue_class": classify_residue(aa_name),
                        "charge": _feature_value(x_lock, r_idx, 20),
                        "hydrophobicity": _feature_value(x_lock, r_idx, 21),
                        "h_bond_donor": _feature_value(x_lock, r_idx, 22),
                        "h_bond_acceptor": _feature_value(x_lock, r_idx, 23),
                        "aromaticity": _feature_value(x_lock, r_idx, 24),
                        "sasa": _feature_value(x_lock, r_idx, 25),
                        "surface_exposure": _feature_value(x_lock, r_idx, 26),
                        "b_factor": _feature_value(x_lock, r_idx, 27),
                        "pocketness": _feature_value(x_lock, r_idx, 28),
                        "planarity": _feature_value(x_lock, r_idx, 29),
                        "linearity": _feature_value(x_lock, r_idx, 30),
                        "curvature": _feature_value(x_lock, r_idx, 31),
                        "density": _feature_value(x_lock, r_idx, 32),
                        "min_dist_to_contact": min_dist,
                        "is_contact": bool(is_contact),
                        "max_delta": max_delta,
                        "mean_delta": mean_delta,
                        "most_affected_pos": max_pos,
                        "most_affected_base": ["A", "C", "G", "T"][max_base],
                        "dna_len": int(len(ans_seq)),
                        "graph_path": str(row["graph_path"]),
                    }
                )
        except Exception as exc:
            logger.warning("Skipping sample %s due to error: %s", sample_id, exc)

    if not records:
        raise RuntimeError("Figure 2 produced no ablation records.")

    ablation_df = pd.DataFrame(records)
    ablation_df.to_parquet(out_dir / "fig2_ablation.parquet", index=False)
    corr_df = compute_ablation_correlations(ablation_df)
    corr_df.to_csv(out_dir / "fig2_correlations.csv", encoding="utf-8-sig")
    write_regression_summary(ablation_df, out_dir / "fig2_regression_summary.txt")
    stats = {
        "n_samples_used": int(ablation_df["sample_id"].nunique()),
        "n_residue_records": int(len(ablation_df)),
        "top_correlations": corr_df.head(8).reset_index().rename(columns={"index": "feature"}).to_dict(orient="records"),
    }
    (out_dir / "fig2_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    render_ablation_figures(ablation_df, corr_df, out_dir)
    return {"output_dir": str(out_dir), **stats}


def main(args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    result = run_residue_ablation(
        generator_ckpt=args.generator_ckpt,
        scorer_ckpt=args.scorer_ckpt,
        metadata_path=args.metadata_path,
        output_dir=args.output_dir,
        n_samples=args.n_samples,
        seed=args.seed,
        device=args.device,
        min_seq_len=args.min_seq_len,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Figure 2 residue ablation analysis.")
    parser.add_argument("--generator_ckpt", default="05_model_output/checkpoints/generator_dpo_official_v4/best.pt")
    parser.add_argument("--scorer_ckpt", default="05_model_output/checkpoints/finetune_all_official_v6/best.pt")
    parser.add_argument("--metadata_path", default="")
    parser.add_argument("--output_dir", default="06_inference/outputs/xai")
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--min_seq_len", type=int, default=5)
    main(parser.parse_args())
