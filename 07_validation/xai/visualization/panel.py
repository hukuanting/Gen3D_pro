"""Renderers for assembling multi-panel XAI figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from scripts.xai.visualization.style import FIG_DPI, set_publication_style


def load_img(path: Path) -> np.ndarray:
    """Load an RGB image for panel assembly."""
    if not path.exists():
        raise FileNotFoundError(path)
    return np.array(Image.open(path).convert("RGB"))


def render_combined_xai_panel(
    scorer_dir: str | Path,
    generator_dir: str | Path,
    output: str | Path,
) -> Path:
    """Render the existing SHAP + attention 2x2 panel."""
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    scorer_dir = Path(scorer_dir)
    generator_dir = Path(generator_dir)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    set_publication_style()
    imgs = [
        load_img(scorer_dir / "shap_bar_top15.png"),
        load_img(generator_dir / "cross_attn_residue_importance.png"),
        load_img(scorer_dir / "shap_summary_beeswarm.png"),
        load_img(generator_dir / "cross_attn_mean.png"),
    ]
    labels = ["A", "B", "C", "D"]
    subtitles = [
        "Scorer: Feature Attribution",
        "Generator: Residue Attention Importance",
        "Scorer: Attribution Summary",
        "Generator: Mean Cross-Attention Heatmap",
    ]
    fig = plt.figure(figsize=(18, 14), dpi=FIG_DPI)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.12, wspace=0.08, left=0.04, right=0.98, top=0.93, bottom=0.04)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]
    for ax, img, label, subtitle in zip(axes, imgs, labels, subtitles):
        ax.imshow(img)
        ax.axis("off")
        ax.text(-0.02, 1.04, label, transform=ax.transAxes, fontsize=18, fontweight="bold", va="top")
        ax.set_title(subtitle, fontsize=11, pad=4)
    fig.suptitle(
        "Explainability Analysis: Aptamer Design Model\n"
        "Left: Discriminative Scorer   |   Right: Conditional Generator",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(output, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return output
