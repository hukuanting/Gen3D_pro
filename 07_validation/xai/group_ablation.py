"""Group-level residue/feature ablation for XAI Figure 3.

This analysis complements per-residue ablation by masking biologically
interpretable groups:

- residue-token groups: ARG, LYS, HIS, ARG+LYS+HIS
- feature groups: positive/negative charge values in x_lock[20]

Outputs:
- fig3_group_ablation_records.csv
- fig3_group_profile_records.csv
- fig3_panelA_sample_group_ablation.png/.pdf
- fig3_panelB_population_group_ablation.png/.pdf
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from tqdm import tqdm

from scripts.modeling.data.generator_data import clean_dna_sequence
from scripts.modeling.inference.generator_inference import AptamerGenerator
from scripts.xai.common import AA_NAMES, load_xai_sample_rows
from scripts.xai.visualization.style import save_figure, set_publication_style

logger = logging.getLogger(__name__)


GROUP_ORDER = [
    "ARG tokens",
    "LYS tokens",
    "HIS tokens",
    "Positive residue tokens",
    "Positive charge feature",
    "Negative charge feature",
]

GROUP_COLORS = {
    "ARG tokens": "#d84a4a",
    "LYS tokens": "#ef8a47",
    "HIS tokens": "#c65fbd",
    "Positive residue tokens": "#9b2f2f",
    "Positive charge feature": "#3f7fba",
    "Negative charge feature": "#5b65c8",
}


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


def _aa_names(x_lock: torch.Tensor, n_res: int) -> list[str]:
    names: list[str] = []
    x_cpu = x_lock.detach().cpu()
    for i in range(n_res):
        onehot = x_cpu[i, :20]
        aa_idx = int(torch.argmax(onehot).item()) if float(onehot.sum().item()) > 0 else -1
        names.append(AA_NAMES[aa_idx] if 0 <= aa_idx < len(AA_NAMES) else "UNK")
    return names


def _delta_summary(full_probs: torch.Tensor, masked_probs: torch.Tensor) -> tuple[np.ndarray, float, float, int, str]:
    delta = (full_probs - masked_probs).abs().detach().cpu()
    per_pos = delta.max(dim=1).values.numpy()
    max_delta = float(delta.max().item())
    mean_delta = float(delta.mean().item())
    max_pos = int(per_pos.argmax()) if per_pos.size else -1
    if max_pos >= 0:
        max_base = int(delta[max_pos].argmax().item())
        base = ["A", "C", "G", "T"][max_base]
    else:
        base = ""
    return per_pos, max_delta, mean_delta, max_pos, base


def _mask_site_tokens(site_emb: torch.Tensor, indices: list[int]) -> torch.Tensor:
    masked = site_emb.clone()
    if indices:
        masked[:, indices, :] = 0.0
    return masked


def _mask_charge_feature_graph(graph: dict, sign: str) -> dict:
    masked = dict(graph)
    x_lock = graph.get("x_lock", graph.get("x")).clone()
    if x_lock.ndim != 2 or x_lock.size(1) <= 20:
        return masked
    if sign == "positive":
        idx = x_lock[:, 20] > 0
    elif sign == "negative":
        idx = x_lock[:, 20] < 0
    else:
        raise ValueError(f"Unknown charge sign: {sign}")
    x_lock[idx, 20] = 0.0
    masked["x_lock"] = x_lock
    if "x" in masked:
        x = masked["x"].clone()
        if x.ndim == 2 and x.size(1) > 20:
            x[idx, 20] = 0.0
            masked["x"] = x
    return masked


def _choose_demo_sample(records_df: pd.DataFrame) -> str:
    eligible = records_df.pivot_table(
        index="sample_id",
        columns="group",
        values="mean_delta",
        aggfunc="first",
    )
    needed = ["ARG tokens", "LYS tokens", "Positive charge feature"]
    eligible = eligible.dropna(subset=[c for c in needed if c in eligible.columns])
    if eligible.empty:
        return str(records_df.groupby("sample_id")["mean_delta"].sum().sort_values(ascending=False).index[0])
    eligible["demo_score"] = eligible[needed].sum(axis=1)
    return str(eligible["demo_score"].sort_values(ascending=False).index[0])


def render_group_ablation_figures(
    records_df: pd.DataFrame,
    profile_df: pd.DataFrame,
    out_dir: str | Path,
    demo_sample_id: str | None = None,
) -> list[Path]:
    out_dir = Path(out_dir)
    set_publication_style()
    written: list[Path] = []

    if demo_sample_id is None:
        demo_sample_id = _choose_demo_sample(records_df)

    demo_profiles = profile_df[profile_df["sample_id"].astype(str).eq(str(demo_sample_id))].copy()
    demo_profiles = demo_profiles[demo_profiles["group"].isin(GROUP_ORDER)]
    if demo_profiles.empty:
        raise RuntimeError("No demo profiles available for Figure 3A.")

    matrix = (
        demo_profiles.pivot_table(index="group", columns="dna_pos", values="delta_pos_max", aggfunc="first")
        .reindex([g for g in GROUP_ORDER if g in set(demo_profiles["group"])])
        .fillna(0.0)
    )
    sample_rows = records_df[records_df["sample_id"].astype(str).eq(str(demo_sample_id))].copy()
    sample_rows["group"] = pd.Categorical(sample_rows["group"], categories=GROUP_ORDER, ordered=True)
    sample_rows = sample_rows.sort_values("group")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        gridspec_kw={"width_ratios": [2.7, 1.0]},
    )
    sns.heatmap(
        matrix,
        ax=axes[0],
        cmap="mako",
        cbar_kws={"label": "Per-position max |Delta P(base)|"},
        linewidths=0.0,
    )
    axes[0].set_title(f"Sample Group Ablation\n{demo_sample_id}", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("DNA position")
    axes[0].set_ylabel("")

    colors = [GROUP_COLORS.get(str(g), "#888888") for g in sample_rows["group"]]
    axes[1].barh(sample_rows["group"].astype(str), sample_rows["mean_delta"], color=colors)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Mean |Delta P|")
    axes[1].set_title("Mean Impact", fontsize=11, fontweight="bold")
    for _, row in sample_rows.iterrows():
        axes[1].text(float(row["mean_delta"]) + 0.0003, str(row["group"]), f"n={int(row['n_masked'])}", va="center", fontsize=8)
    fig.tight_layout()
    written.extend(save_figure(fig, out_dir / "fig3_panelA_sample_group_ablation"))

    pop_df = records_df[records_df["group"].isin(GROUP_ORDER)].copy()
    pop_df["group"] = pd.Categorical(pop_df["group"], categories=GROUP_ORDER, ordered=True)
    pivot = pop_df.pivot_table(index="sample_id", columns="group", values="mean_delta", aggfunc="first")
    corr = pivot.corr(method="spearman", min_periods=5)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )
    sns.boxplot(
        data=pop_df,
        x="group",
        y="mean_delta",
        order=GROUP_ORDER,
        palette=GROUP_COLORS,
        showfliers=False,
        ax=axes[0],
    )
    sns.stripplot(
        data=pop_df,
        x="group",
        y="mean_delta",
        order=GROUP_ORDER,
        color="black",
        alpha=0.18,
        size=2.2,
        ax=axes[0],
    )
    axes[0].set_title(f"Group Ablation Across Samples\nN={pop_df['sample_id'].nunique()}", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Mean |Delta P(base)|")
    axes[0].tick_params(axis="x", rotation=35)
    for label in axes[0].get_xticklabels():
        label.set_horizontalalignment("right")

    sns.heatmap(
        corr.reindex(GROUP_ORDER, axis=0).reindex(GROUP_ORDER, axis=1),
        ax=axes[1],
        cmap="vlag",
        vmin=-1,
        vmax=1,
        center=0,
        annot=True,
        fmt=".2f",
        cbar_kws={"label": "Spearman rho"},
    )
    axes[1].set_title("Trend Similarity", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    fig.tight_layout()
    written.extend(save_figure(fig, out_dir / "fig3_panelB_population_group_ablation"))

    return written


def run_group_ablation(
    generator_ckpt: str | Path,
    scorer_ckpt: str | Path,
    metadata_path: str | Path | None = None,
    output_dir: str | Path = "06_inference/outputs/xai",
    n_samples: int = 300,
    seed: int = 42,
    device: str = "auto",
    min_seq_len: int = 5,
    demo_sample_id: str | None = None,
) -> dict:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(device)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    samples = load_xai_sample_rows(metadata_path, n_samples=n_samples, seed=seed)
    generator = AptamerGenerator(generator_ckpt, scorer_checkpoint_path=scorer_ckpt, device=device)

    records: list[dict] = []
    profiles: list[dict] = []

    for _, row in tqdm(samples.iterrows(), total=len(samples), desc="fig3 group ablation"):
        sample_id = str(row.get("sample_id", row.get("record_id", "")))
        ans_seq = clean_dna_sequence(str(row["aptamer_sequence_model"]))
        if len(ans_seq) < int(min_seq_len):
            continue
        try:
            graph = _load_graph(row["graph_path"])
            site_emb_full, site_mask = generator.encode_site(graph, return_mask=True)
            if site_emb_full.ndim != 3:
                continue
            full_probs = generator.teacher_forced_probs(site_emb_full, ans_seq, site_mask=site_mask)
            if full_probs.numel() == 0:
                continue

            x_lock = graph.get("x_lock", graph.get("x")).detach().cpu().float()
            valid_n = int(site_mask[0].sum().item()) if site_mask is not None else int(site_emb_full.size(1))
            n_res = min(valid_n, int(x_lock.size(0)), int(site_emb_full.size(1)))
            aa_names = _aa_names(x_lock, n_res)
            charge = x_lock[:n_res, 20] if x_lock.ndim == 2 and x_lock.size(1) > 20 else torch.zeros(n_res)

            token_groups = {
                "ARG tokens": [i for i, aa in enumerate(aa_names) if aa == "ARG"],
                "LYS tokens": [i for i, aa in enumerate(aa_names) if aa == "LYS"],
                "HIS tokens": [i for i, aa in enumerate(aa_names) if aa == "HIS"],
                "Positive residue tokens": [i for i, aa in enumerate(aa_names) if aa in {"ARG", "LYS", "HIS"}],
            }

            group_probs: dict[str, tuple[torch.Tensor, int, str]] = {}
            for group_name, idxs in token_groups.items():
                if not idxs:
                    continue
                masked_emb = _mask_site_tokens(site_emb_full, idxs)
                group_probs[group_name] = (
                    generator.teacher_forced_probs(masked_emb, ans_seq, site_mask=site_mask),
                    len(idxs),
                    "residue_token_zero",
                )

            for sign, group_name in [
                ("positive", "Positive charge feature"),
                ("negative", "Negative charge feature"),
            ]:
                mask_count = int((charge > 0).sum().item()) if sign == "positive" else int((charge < 0).sum().item())
                if mask_count <= 0:
                    continue
                masked_graph = _mask_charge_feature_graph(graph, sign)
                masked_emb, masked_site_mask = generator.encode_site(masked_graph, return_mask=True)
                group_probs[group_name] = (
                    generator.teacher_forced_probs(masked_emb, ans_seq, site_mask=masked_site_mask),
                    mask_count,
                    "x_lock_charge_zero",
                )

            for group_name, (masked_probs, n_masked, mask_type) in group_probs.items():
                per_pos, max_delta, mean_delta, max_pos, max_base = _delta_summary(full_probs, masked_probs)
                records.append(
                    {
                        "sample_id": sample_id,
                        "record_id": str(row.get("record_id", "")),
                        "group": group_name,
                        "mask_type": mask_type,
                        "n_masked": int(n_masked),
                        "dna_len": int(len(ans_seq)),
                        "max_delta": max_delta,
                        "mean_delta": mean_delta,
                        "most_affected_pos": max_pos,
                        "most_affected_base": max_base,
                        "graph_path": str(row["graph_path"]),
                    }
                )
                for pos_idx, value in enumerate(per_pos):
                    profiles.append(
                        {
                            "sample_id": sample_id,
                            "group": group_name,
                            "dna_pos": int(pos_idx),
                            "delta_pos_max": float(value),
                            "dna_len": int(len(ans_seq)),
                        }
                    )
        except Exception as exc:
            logger.warning("Skipping sample %s due to error: %s", sample_id, exc)

    if not records:
        raise RuntimeError("Group ablation produced no records.")

    records_df = pd.DataFrame(records)
    profile_df = pd.DataFrame(profiles)
    records_df.to_csv(out_dir / "fig3_group_ablation_records.csv", index=False, encoding="utf-8-sig")
    profile_df.to_csv(out_dir / "fig3_group_profile_records.csv", index=False, encoding="utf-8-sig")

    if demo_sample_id is None:
        demo_sample_id = _choose_demo_sample(records_df)
    render_group_ablation_figures(records_df, profile_df, out_dir, demo_sample_id=demo_sample_id)

    summary = {
        "n_requested_samples": int(n_samples),
        "n_samples_with_records": int(records_df["sample_id"].nunique()),
        "n_group_records": int(len(records_df)),
        "demo_sample_id": str(demo_sample_id),
        "group_summary": records_df.groupby("group")["mean_delta"].agg(["count", "median", "mean", "max"]).reset_index().to_dict(orient="records"),
    }
    (out_dir / "fig3_group_ablation_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    summary = run_group_ablation(
        generator_ckpt=args.generator_ckpt,
        scorer_ckpt=args.scorer_ckpt,
        metadata_path=args.metadata_path,
        output_dir=args.output_dir,
        n_samples=args.n_samples,
        seed=args.seed,
        device=args.device,
        min_seq_len=args.min_seq_len,
        demo_sample_id=args.demo_sample_id or None,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run group-level residue/feature ablation analysis.")
    parser.add_argument("--generator_ckpt", default="05_model_output/checkpoints/generator_dpo_official_v4/best.pt")
    parser.add_argument("--scorer_ckpt", default="05_model_output/checkpoints/finetune_all_official_v6/best.pt")
    parser.add_argument("--metadata_path", default="")
    parser.add_argument("--output_dir", default="06_inference/outputs/xai")
    parser.add_argument("--n_samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--min_seq_len", type=int, default=5)
    parser.add_argument("--demo_sample_id", default="")
    main(parser.parse_args())
