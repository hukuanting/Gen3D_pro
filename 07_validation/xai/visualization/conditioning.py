"""Renderers for Figure 1: conditioning signal validation.

本檔只處理圖表，不處理模型推論或 metric 計算。對應
`xai_agent_task_spec.md` 圖 1 Panel A/B/C。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.xai.visualization.style import save_figure, set_publication_style, significance_label

COND_ORDER = ["null_zero", "null_cross_pdb", "null_random", "cond"]
COND_LABEL_MAP = {
    "null_zero": "Null\n(zero)",
    "null_cross_pdb": "Null\n(cross-PDB)",
    "null_random": "Null\n(random)",
    "cond": "Conditioned\n(protein)",
}
COND_PALETTE = {
    "null_zero": "#b0c4de",
    "null_cross_pdb": "#6f8faf",
    "null_random": "#87a0b8",
    "cond": "#d64c4c",
}


def _get_stat(stats: dict | None, metric: str, baseline: str) -> float | None:
    if not stats:
        return None
    value = stats.get(metric, {}).get(f"cond_vs_{baseline}", {}).get("p_value")
    try:
        return float(value)
    except Exception:
        return None


def _get_stat_row(stats: dict | None, metric: str, baseline: str) -> dict:
    if not stats:
        return {}
    row = stats.get(metric, {}).get(f"cond_vs_{baseline}", {})
    return row if isinstance(row, dict) else {}


def _active_order(plot_df: pd.DataFrame) -> list[str]:
    present = set(plot_df["cond_type"].astype(str))
    return [ct for ct in COND_ORDER if ct in present]


def _active_labels(order: list[str]) -> list[str]:
    return [COND_LABEL_MAP.get(ct, ct.replace("_", "\n")) for ct in order]


def _plot_violin_or_box(ax, plot_df: pd.DataFrame, metric: str, order: list[str]) -> None:
    """Use seaborn when available; fallback to matplotlib boxplot + jitter."""
    try:
        import seaborn as sns  # type: ignore

        sns.violinplot(
            data=plot_df,
            x="cond_type",
            y=metric,
            hue="cond_type",
            order=order,
            hue_order=order,
            palette=COND_PALETTE,
            inner="quartile",
            cut=0,
            legend=False,
            ax=ax,
        )
        sns.stripplot(
            data=plot_df,
            x="cond_type",
            y=metric,
            order=order,
            color="k",
            alpha=0.15,
            size=2,
            ax=ax,
        )
    except Exception:
        values = [plot_df.loc[plot_df["cond_type"].eq(ct), metric].dropna().to_numpy() for ct in order]
        ax.boxplot(values, labels=_active_labels(order), showfliers=False, patch_artist=True)
        rng = np.random.default_rng(42)
        for i, vals in enumerate(values, start=1):
            jitter = rng.normal(loc=i, scale=0.035, size=len(vals))
            ax.scatter(jitter, vals, color="k", alpha=0.15, s=8)
        for patch, ct in zip(ax.artists, order):
            patch.set_facecolor(COND_PALETTE[ct])


def render_conditioning_figures(
    agg: pd.DataFrame,
    pivot: pd.DataFrame,
    stats: dict | None,
    output_dir: str | Path,
) -> list[Path]:
    """Render Figure 1 panels and save both PDF/PNG.

    Input:
        agg: per sample x cond_type aggregation table。
        pivot: wide table produced by `agg.pivot(...)`。
        stats: Wilcoxon/significance result dict。
    """
    import matplotlib.pyplot as plt

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_publication_style()
    written: list[Path] = []

    plot_df = agg[agg["cond_type"].isin(COND_ORDER)].copy()
    order = _active_order(plot_df)
    labels = _active_labels(order)
    is_single_sequence = bool(plot_df.get("n_generated", pd.Series([2])).max() <= 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    edit_label = "Edit Similarity to Ground Truth"
    kmer_label = "4-mer Jaccard to Ground Truth"
    metric_labels = [
        ("best_edit_sim", edit_label),
        ("best_kmer_jacc", kmer_label),
    ]
    for ax, (metric, label) in zip(axes, metric_labels):
        _plot_violin_or_box(ax, plot_df, metric, order)
        for i, ct in enumerate(order):
            vals = plot_df.loc[plot_df["cond_type"].eq(ct), metric].dropna()
            if vals.empty:
                continue
            med = vals.median()
            ax.text(i, med + 0.005, f"{med:.3f}", ha="center", fontsize=9, fontweight="bold")

        ymax = float(plot_df[metric].max()) if len(plot_df) else 1.0
        zero_sig = significance_label(_get_stat(stats, metric, "null_zero"))
        cross_sig = significance_label(_get_stat(stats, metric, "null_cross_pdb"))
        sig = zero_sig if not cross_sig or zero_sig == cross_sig else f"{zero_sig}/{cross_sig}".strip("/")
        if sig:
            cond_x = order.index("cond") if "cond" in order else len(order) - 1
            ax.text(cond_x, min(1.0, ymax + 0.04), sig, ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(label, fontsize=11)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_title(label.replace(" to Ground Truth", ""), fontsize=12, fontweight="bold")
        ax.set_ylim(bottom=0.0, top=min(1.05, max(0.1, ymax + 0.08)))

    fig.tight_layout()
    written.extend(save_figure(fig, out_dir / "fig1_panelA_violin"))

    fig, ax = plt.subplots(figsize=(7, 5))
    for ct, color, label in [
        ("null_zero", "#b0c4de", "Null (zero embedding)"),
        ("null_cross_pdb", "#6f8faf", "Null (different PDB embedding)"),
        ("null_random", "#87a0b8", "Null (random embedding)"),
        ("cond", "#d64c4c", "Protein-Conditioned"),
    ]:
        vals = np.sort(agg.loc[agg["cond_type"].eq(ct), "best_edit_sim"].dropna().to_numpy())
        if vals.size == 0:
            continue
        cdf = np.arange(1, vals.size + 1) / float(vals.size)
        ax.plot(vals, cdf, color=color, linewidth=2.5, label=label)
    ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.5, label="0.5 threshold")
    ax.set_xlabel("Edit Similarity to Ground Truth", fontsize=12)
    ax.set_ylabel("Cumulative Fraction of Samples", fontsize=12)
    ax.set_title("Edit Similarity Distribution", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    fig.tight_layout()
    written.extend(save_figure(fig, out_dir / "fig1_panelB_cdf"))

    scatter_baseline = "null_cross_pdb" if "null_cross_pdb" in set(pivot["best_edit_sim"].columns) else "null_zero"
    baseline_name = COND_LABEL_MAP.get(scatter_baseline, scatter_baseline).replace("\n", " ")
    cond_vals = pivot["best_edit_sim"]["cond"].dropna()
    base_vals = pivot["best_edit_sim"][scatter_baseline].dropna()
    common_idx = cond_vals.index.intersection(base_vals.index)
    fig, ax = plt.subplots(figsize=(6, 6))
    x = base_vals.loc[common_idx].to_numpy()
    y = cond_vals.loc[common_idx].to_numpy()
    ax.scatter(x, y, alpha=0.4, s=20, color="#d64c4c")
    lims = [0, 1]
    ax.plot(lims, lims, "k--", alpha=0.5, linewidth=1)
    pct_above = float((y > x).mean() * 100.0) if len(x) else 0.0
    ax.text(
        0.05,
        0.92,
        f"{pct_above:.1f}% better",
        transform=ax.transAxes,
        fontsize=11,
        color="#d64c4c",
        fontweight="bold",
    )
    stat = _get_stat_row(stats, "best_edit_sim", scatter_baseline)
    p_value = stat.get("p_value")
    med_delta = stat.get("median_delta")
    if p_value is not None and med_delta is not None:
        ax.text(
            0.05,
            0.82,
            f"p={float(p_value):.2e}\nmedian delta={float(med_delta):+.3f}",
            transform=ax.transAxes,
            fontsize=10,
            color="#333333",
            bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.85, "boxstyle": "round,pad=0.25"},
        )
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(f"{baseline_name} Similarity", fontsize=12)
    ax.set_ylabel("Conditioned Similarity", fontsize=12)
    ax.set_title("Per-Sample Similarity", fontsize=12, fontweight="bold")
    fig.tight_layout()
    written.extend(save_figure(fig, out_dir / "fig1_panelC_scatter"))

    if "mean_scorer_compatibility" in agg.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        score_df = agg[agg["cond_type"].isin(order)].copy()
        _plot_violin_or_box(ax, score_df, "mean_scorer_compatibility", order)
        for i, ct in enumerate(order):
            vals = score_df.loc[score_df["cond_type"].eq(ct), "mean_scorer_compatibility"].dropna()
            if vals.empty:
                continue
            med = vals.median()
            ax.text(i, med, f"{med:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        cross_row = _get_stat_row(stats, "mean_scorer_compatibility", "null_cross_pdb")
        zero_row = _get_stat_row(stats, "mean_scorer_compatibility", "null_zero")
        note_parts = []
        if zero_row:
            note_parts.append(f"vs zero p={float(zero_row.get('p_value', np.nan)):.2e}")
        if cross_row:
            note_parts.append(f"vs cross-PDB p={float(cross_row.get('p_value', np.nan)):.2e}")
        if note_parts:
            ax.text(
                0.02,
                0.96,
                "\n".join(note_parts),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.85, "boxstyle": "round,pad=0.25"},
            )
        ax.set_xlabel("")
        ax.set_ylabel("Scorer Compatibility Score", fontsize=12)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_title(
            "Scorer Compatibility",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()
        written.extend(save_figure(fig, out_dir / "fig1_panelD_scorer_score"))
    return written
