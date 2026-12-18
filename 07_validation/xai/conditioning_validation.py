"""Figure 1 pipeline: protein-conditioning signal validation.

對應 `xai_agent_task_spec.md` 圖 1：
1. 從 per-site metadata 選出有 ground-truth aptamer 且 graph 可載入的樣本。
2. 對同一 protein site 建立三種條件：cond / null_zero / null_cross_pdb。
3. 每組預設生成 1 條序列，計算與 ground truth 的 sequence similarity。
4. 將生成序列丟回 discriminator/scorer，評估 target protein-site compatibility。
5. 做 per-sample 聚合、paired 統計，最後交給 visualization renderer。

與 spec 的差異：
- 目前 workspace 的 master metadata 沒有 graph_path，因此預設改用實際可用的
  `03_training_data/finetune/metadata.parquet`。
- plotting 完全集中到 `scripts.xai.visualization.conditioning`。
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from scripts.modeling.data.generator_data import clean_dna_sequence
from scripts.modeling.inference.generator_inference import AptamerGenerator
from scripts.modeling.inference.predictor import AptamerPredictor
from scripts.xai.common import load_xai_sample_rows
from scripts.xai.sequence_metrics import gc_diff, kmer_jaccard, normalized_edit_similarity
from scripts.xai.visualization.conditioning import render_conditioning_figures

logger = logging.getLogger(__name__)


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def _load_graph(path: str | Path) -> dict:
    """Load a saved graph dict without modifying the dataset."""
    graph = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(graph, dict):
        raise TypeError(f"Expected graph dict, got {type(graph)!r} from {path}")
    return graph


def _graph_prefix4(path_or_id: str | Path) -> str:
    """Return the first four filename characters used as PDB-family key.

    對應使用者要求：cross-sample protein embedding 必須來自檔名前四碼不同
    的 graph，例如 `1A0A_all_c_S1.pt` 的 key 是 `1A0A`。
    """
    stem = Path(str(path_or_id)).stem
    return stem[:4].upper()


def _is_blind_hotspot_graph(path_or_id: str | Path) -> bool:
    stem = Path(str(path_or_id)).stem.upper()
    return bool(re.search(r"(^|[_-])BH\d*$", stem) or "_BH" in stem)


def load_pretrain_cross_pool(
    pairs_path: str | Path = "03_training_data/pretrain/pairs.parquet",
    graph_dir: str | Path = "03_training_data/pretrain/graphs",
    max_pool: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Build candidate pool for `null_cross_pdb`.

    Input:
        `03_training_data/pretrain/pairs.parquet` rows with sample_id like `1A0A_all_c_S1`.

    Output:
        DataFrame columns: sample_id, graph_path, prefix4。

    Filter:
        - graph exists
        - filename is site graph (`*_S*.pt`)
        - filename is not blind-hotspot (`*_BH*.pt`)
    """
    pairs_path = Path(pairs_path)
    graph_dir = Path(graph_dir)
    if not pairs_path.exists():
        raise FileNotFoundError(f"pretrain pairs parquet not found: {pairs_path}")
    if not graph_dir.exists():
        raise FileNotFoundError(f"pretrain graph_dir not found: {graph_dir}")

    df = pd.read_parquet(pairs_path, columns=["sample_id"]).drop_duplicates().copy()
    df["sample_id"] = df["sample_id"].astype(str)
    df = df[df["sample_id"].str.contains("_S", regex=False)].copy()
    df = df[~df["sample_id"].map(_is_blind_hotspot_graph)].copy()
    df["graph_path"] = df["sample_id"].map(lambda s: str(graph_dir / f"{s}.pt"))
    df = df[df["graph_path"].map(lambda p: Path(p).exists())].copy()
    df["prefix4"] = df["sample_id"].map(_graph_prefix4)
    if max_pool > 0 and len(df) > int(max_pool):
        df = df.sample(n=int(max_pool), random_state=int(seed)).copy()
    out = df.reset_index(drop=True)
    if out.empty:
        raise RuntimeError(f"No valid pretrain cross-PDB graph candidates found from {pairs_path}")
    return out


def _choose_cross_row(pool: pd.DataFrame, target_prefix4: str, sample_index: int, seed: int) -> pd.Series:
    """Choose a deterministic cross-PDB baseline row with prefix4 != target."""
    candidates = pool[pool["prefix4"].astype(str).str.upper().ne(str(target_prefix4).upper())]
    if candidates.empty:
        raise RuntimeError(f"No cross-PDB candidate available for target prefix {target_prefix4}")
    # Deterministic per target; avoids repeatedly using the first row while keeping runs reproducible.
    pick = (int(seed) * 1000003 + int(sample_index) * 9176) % len(candidates)
    return candidates.iloc[int(pick)]


def _condition_variants(
    site_emb: torch.Tensor,
    site_mask: torch.Tensor | None,
    cross_site_emb: torch.Tensor | None = None,
    cross_site_mask: torch.Tensor | None = None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
    """Create cond/null embeddings while preserving tensor shape.

    site_emb:
        - preferred [1, N_site, H] from multi-token site conditioning。
        - legacy [1, H] pooled vector。
    """
    out: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {
        "cond": (site_emb, site_mask),
        "null_zero": (torch.zeros_like(site_emb), site_mask),
    }
    if cross_site_emb is not None:
        out["null_cross_pdb"] = (cross_site_emb, cross_site_mask)
    return out


def score_generation_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add edit/kmer/GC metrics to generated sequence rows."""
    scored = df.copy()
    scored["edit_sim"] = scored.apply(lambda r: normalized_edit_similarity(r["generated_seq"], r["ans_seq"]), axis=1)
    scored["kmer_jacc"] = scored.apply(lambda r: kmer_jaccard(r["generated_seq"], r["ans_seq"], k=4), axis=1)
    scored["gc_diff"] = scored.apply(lambda r: gc_diff(r["generated_seq"], r["ans_seq"]), axis=1)
    return scored


def add_target_scorer_scores(
    df: pd.DataFrame,
    scorer: AptamerPredictor,
    batch_size: int = 128,
) -> pd.DataFrame:
    """Score generated aptamers against their original target protein site.

    對應使用者新增需求：把 cond / null_zero / null_cross_pdb 產生的
    aptamer 再輸入 discriminator，畫出它們和 target protein site 的
    compatibility score 分布。

    注意：`null_cross_pdb` 只用 cross-PDB embedding 來「生成」序列；
    scorer 評估時仍使用原本 target graph，才能回答 generated aptamer
    是否適合目標 protein site。
    """
    out = df.copy()
    out["scorer_compatibility_score"] = np.nan
    out["scorer_kd_proxy"] = np.nan

    for graph_path, sub in tqdm(out.groupby("graph_path", sort=False), desc="fig1 scorer"):
        graph = _load_graph(graph_path)
        seqs = sub["generated_seq"].astype(str).tolist()
        rows = scorer.predict(graph, seqs, batch_size=batch_size)
        if len(rows) != len(sub):
            raise RuntimeError(f"scorer returned {len(rows)} rows for {len(sub)} sequences at {graph_path}")
        idx = sub.index.to_list()
        out.loc[idx, "scorer_compatibility_score"] = [float(r.get("compatibility_score", np.nan)) for r in rows]
        out.loc[idx, "scorer_kd_proxy"] = [float(r.get("kd_proxy", np.nan)) for r in rows]
    return out


def aggregate_conditioning_scores(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-sample aggregation and paired pivot.

    若 `k_per_condition=1`，best/mean 都等於單條生成序列本身；若使用者
    額外指定 K>1，similarity 仍保留 best-of-K，scorer score 則用 mean
    與 best 同時輸出。
    """
    agg_kwargs = {
        "best_edit_sim": ("edit_sim", "max"),
        "best_kmer_jacc": ("kmer_jacc", "max"),
        "mean_gc_diff": ("gc_diff", "mean"),
        "n_generated": ("generated_seq", "count"),
    }
    if "scorer_compatibility_score" in df.columns:
        agg_kwargs.update(
            {
                "mean_scorer_compatibility": ("scorer_compatibility_score", "mean"),
                "best_scorer_compatibility": ("scorer_compatibility_score", "max"),
                "mean_scorer_kd_proxy": ("scorer_kd_proxy", "mean"),
            }
        )
    agg = df.groupby(["sample_id", "cond_type"]).agg(**agg_kwargs).reset_index()
    pivot_metrics = ["best_edit_sim", "best_kmer_jacc", "mean_gc_diff"]
    if "mean_scorer_compatibility" in agg.columns:
        pivot_metrics.extend(["mean_scorer_compatibility", "best_scorer_compatibility"])
    pivot = agg.pivot(index="sample_id", columns="cond_type", values=pivot_metrics)
    return agg, pivot


def _binomial_sign_test_greater(diff: np.ndarray) -> tuple[float, float]:
    """Fallback paired one-sided sign test when scipy is unavailable."""
    non_zero = diff[np.abs(diff) > 1e-12]
    n = int(non_zero.size)
    if n == 0:
        return 0.0, 1.0
    wins = int((non_zero > 0).sum())
    p = sum(math.comb(n, k) for k in range(wins, n + 1)) * (0.5**n)
    return float(wins), float(p)


def paired_conditioning_stats(pivot: pd.DataFrame) -> dict:
    """Run paired tests for cond > null baselines."""
    stats: dict[str, dict] = {}
    present_cond_types = set(pivot.columns.get_level_values(1))
    baselines = [ct for ct in ["null_zero", "null_cross_pdb", "null_random", "null_shuffle"] if ct in present_cond_types]
    metrics = [m for m in ["best_edit_sim", "best_kmer_jacc", "mean_scorer_compatibility", "best_scorer_compatibility"] if m in pivot.columns.get_level_values(0)]
    for metric in metrics:
        stats[metric] = {}
        cond = pivot[metric]["cond"].dropna()
        for baseline in baselines:
            base = pivot[metric][baseline].dropna()
            idx = cond.index.intersection(base.index)
            cond_vals = cond.loc[idx].astype(float).to_numpy()
            base_vals = base.loc[idx].astype(float).to_numpy()
            diff = cond_vals - base_vals
            method = "binomial_sign_test_fallback"
            stat, p_value = _binomial_sign_test_greater(diff)
            try:
                from scipy.stats import wilcoxon  # type: ignore

                if np.allclose(diff, 0.0):
                    stat, p_value = 0.0, 1.0
                else:
                    stat, p_value = wilcoxon(cond_vals, base_vals, alternative="greater")
                method = "scipy.stats.wilcoxon"
            except Exception:
                pass
            stats[metric][f"cond_vs_{baseline}"] = {
                "method": method,
                "n_pairs": int(len(idx)),
                "statistic": float(stat),
                "p_value": float(p_value),
                "median_delta": float(np.median(diff)) if diff.size else float("nan"),
                "fraction_cond_greater": float((diff > 0).mean()) if diff.size else float("nan"),
            }
    return stats


def run_conditioning_validation(
    generator_ckpt: str | Path,
    scorer_ckpt: str | Path,
    metadata_path: str | Path | None = None,
    cross_pairs_path: str | Path = "03_training_data/pretrain/pairs.parquet",
    cross_graph_dir: str | Path = "03_training_data/pretrain/graphs",
    cross_pool_size: int = 5000,
    output_dir: str | Path = "06_inference/outputs/xai",
    n_samples: int = 300,
    k_per_condition: int = 20,
    scorer_batch_size: int = 128,
    seed: int = 42,
    device: str = "auto",
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
) -> dict:
    """Execute Figure 1 end to end."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(device)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    samples = load_xai_sample_rows(metadata_path, n_samples=n_samples, seed=seed)
    samples.to_csv(out_dir / "fig1_samples.csv", index=False, encoding="utf-8-sig")
    logger.info("Selected %d samples for Figure 1", len(samples))
    cross_pool = load_pretrain_cross_pool(cross_pairs_path, cross_graph_dir, max_pool=cross_pool_size, seed=seed)
    cross_pool.to_csv(out_dir / "fig1_cross_pdb_pool.csv", index=False, encoding="utf-8-sig")

    generator = AptamerGenerator(generator_ckpt, scorer_checkpoint_path=scorer_ckpt, device=device)
    records: list[dict] = []
    for sample_index, (_, row) in enumerate(tqdm(samples.iterrows(), total=len(samples), desc="fig1 conditioning")):
        sample_id = str(row.get("sample_id", row.get("record_id", "")))
        ans_seq = clean_dna_sequence(str(row["aptamer_sequence_model"]))
        if not ans_seq:
            continue
        try:
            graph = _load_graph(row["graph_path"])
            site_emb, site_mask = generator.encode_site(graph, return_mask=True)
            target_prefix4 = _graph_prefix4(row["graph_path"])
            cross_row = _choose_cross_row(cross_pool, target_prefix4, sample_index, seed)
            if str(cross_row["prefix4"]).upper() == target_prefix4.upper():
                raise RuntimeError(f"cross-PDB invariant failed for {sample_id}: {target_prefix4}")
            cross_graph = _load_graph(cross_row["graph_path"])
            cross_site_emb, cross_site_mask = generator.encode_site(cross_graph, return_mask=True)
            variants = _condition_variants(site_emb, site_mask, cross_site_emb, cross_site_mask)
            for cond_type, (emb, mask) in variants.items():
                seqs = generator.generate(
                    site_emb=emb,
                    site_mask=mask,
                    num_candidates=int(k_per_condition),
                    target_len=len(ans_seq),
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    deduplicate=False,
                )
                for seq in seqs:
                    records.append(
                        {
                            "sample_id": sample_id,
                            "record_id": str(row.get("record_id", "")),
                            "cond_type": cond_type,
                            "generated_seq": clean_dna_sequence(seq),
                            "ans_seq": ans_seq,
                            "dna_len": int(len(ans_seq)),
                            "graph_path": str(row["graph_path"]),
                            "target_prefix4": target_prefix4,
                            "cross_sample_id": str(cross_row["sample_id"]) if cond_type == "null_cross_pdb" else "",
                            "cross_graph_path": str(cross_row["graph_path"]) if cond_type == "null_cross_pdb" else "",
                            "cross_prefix4": str(cross_row["prefix4"]) if cond_type == "null_cross_pdb" else "",
                        }
                    )
        except Exception as exc:
            logger.warning("Skipping sample %s due to error: %s", sample_id, exc)

    if not records:
        raise RuntimeError("Figure 1 produced no generated sequences.")

    generated = pd.DataFrame(records)
    generated.to_parquet(out_dir / "fig1_generated_seqs.parquet", index=False)
    scored = score_generation_dataframe(generated)
    scored = add_target_scorer_scores(scored, generator.scorer, batch_size=scorer_batch_size)
    scored.to_parquet(out_dir / "fig1_scored.parquet", index=False)
    agg, pivot = aggregate_conditioning_scores(scored)
    agg.to_parquet(out_dir / "fig1_aggregate.parquet", index=False)
    stats = paired_conditioning_stats(pivot)
    (out_dir / "fig1_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    render_conditioning_figures(agg, pivot, stats, out_dir)
    return {
        "n_samples_requested": int(n_samples),
        "n_samples_used": int(scored["sample_id"].nunique()),
        "n_rows": int(len(scored)),
        "output_dir": str(out_dir),
        "stats": stats,
    }


def main(args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    result = run_conditioning_validation(
        generator_ckpt=args.generator_ckpt,
        scorer_ckpt=args.scorer_ckpt,
        metadata_path=args.metadata_path,
        cross_pairs_path=args.cross_pairs_path,
        cross_graph_dir=args.cross_graph_dir,
        cross_pool_size=args.cross_pool_size,
        output_dir=args.output_dir,
        n_samples=args.n_samples,
        k_per_condition=args.k_per_condition,
        seed=args.seed,
        device=args.device,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        scorer_batch_size=args.scorer_batch_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Figure 1 conditioning signal validation.")
    parser.add_argument("--generator_ckpt", default="05_model_output/checkpoints/generator_dpo_official_v4/best.pt")
    parser.add_argument("--scorer_ckpt", default="05_model_output/checkpoints/finetune_all_official_v6/best.pt")
    parser.add_argument("--metadata_path", default="")
    parser.add_argument("--cross_pairs_path", default="03_training_data/pretrain/pairs.parquet")
    parser.add_argument("--cross_graph_dir", default="03_training_data/pretrain/graphs")
    parser.add_argument("--cross_pool_size", type=int, default=5000)
    parser.add_argument("--output_dir", default="06_inference/outputs/xai")
    parser.add_argument("--n_samples", type=int, default=300)
    parser.add_argument("--k_per_condition", type=int, default=1)
    parser.add_argument("--scorer_batch_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    main(parser.parse_args())
