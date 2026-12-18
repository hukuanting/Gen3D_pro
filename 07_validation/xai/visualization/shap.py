"""Renderers for scorer SHAP / attribution figures.

Pipeline 只提供 attribution tensor；本檔集中所有 SHAP summary、bar、
waterfall-style、dependence plot 的 rendering。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.xai.common import XLOCK_FEATURE_NAMES
from scripts.xai.visualization.style import FIG_DPI, save_figure, set_publication_style


def render_scorer_shap_figures(
    shap_values: np.ndarray,
    test_xlocks: np.ndarray,
    output_dir: str | Path,
) -> list[Path]:
    """Render all scorer attribution figures used by current XAI scripts."""
    import matplotlib.pyplot as plt

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_publication_style()
    shap_values = np.asarray(shap_values)
    test_xlocks = np.asarray(test_xlocks)
    if shap_values.ndim > 2:
        shap_values = np.squeeze(shap_values)

    written: list[Path] = []
    try:
        import shap  # type: ignore

        plt.figure(figsize=(8, 10))
        shap.summary_plot(shap_values, test_xlocks, feature_names=XLOCK_FEATURE_NAMES, show=False, max_display=20)
        plt.title("SHAP Feature Importance\n(Protein Site to Compatibility Logit)", fontweight="bold")
        plt.tight_layout()
        path = out_dir / "shap_summary_beeswarm.png"
        plt.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
        written.append(path)
        plt.close()
    except Exception:
        mean_abs = np.abs(shap_values).mean(axis=0)
        top = np.argsort(mean_abs)[::-1][:20]
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.barh([XLOCK_FEATURE_NAMES[i] for i in top[::-1]], mean_abs[top[::-1]], color="#3A7EBD")
        ax.set_xlabel("Mean |Attribution|")
        ax.set_title("Feature Attribution Summary\n(SHAP-compatible fallback)", fontweight="bold")
        written.extend(save_figure(fig, out_dir / "shap_summary_beeswarm", formats=("png",)))

    mean_abs = np.abs(shap_values).mean(axis=0)
    sorted_idx = np.argsort(mean_abs)[::-1][:15]
    fig, ax = plt.subplots(figsize=(8, 6))
    vals = mean_abs[sorted_idx[::-1]]
    bars = ax.barh([XLOCK_FEATURE_NAMES[i] for i in sorted_idx[::-1]], vals, color="#E84B3C")
    ax.set_xlabel("Mean |Attribution|")
    ax.set_title("Top 15 Features Driving Compatibility Logit", fontweight="bold")
    for bar, val in zip(bars, vals):
        ax.text(val + max(vals.max() * 0.01, 1e-6), bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8)
    written.extend(save_figure(fig, out_dir / "shap_bar_top15", formats=("png",)))

    shap_sums = shap_values.sum(axis=1)
    for label, idx in [("high_score", int(np.argmax(shap_sums))), ("low_score", int(np.argmin(shap_sums)))]:
        order = np.argsort(np.abs(shap_values[idx]))[::-1][:15]
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = ["#E84B3C" if shap_values[idx, i] >= 0 else "#3A7EBD" for i in order[::-1]]
        ax.barh([XLOCK_FEATURE_NAMES[i] for i in order[::-1]], shap_values[idx, order[::-1]], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Attribution")
        ax.set_title(f"Waterfall-Style Attribution: {label.replace('_', ' ').title()}", fontweight="bold")
        written.extend(save_figure(fig, out_dir / f"shap_waterfall_{label}", formats=("png",)))

    top2 = np.argsort(mean_abs)[::-1][:2]
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(test_xlocks[:, top2[0]], shap_values[:, top2[0]], c=test_xlocks[:, top2[1]], cmap="viridis", s=24)
    ax.set_xlabel(XLOCK_FEATURE_NAMES[top2[0]])
    ax.set_ylabel("Attribution")
    ax.set_title(f"Dependence: {XLOCK_FEATURE_NAMES[top2[0]]}", fontweight="bold")
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label(XLOCK_FEATURE_NAMES[top2[1]])
    written.extend(save_figure(fig, out_dir / "shap_dependence_top2", formats=("png",)))
    return written
