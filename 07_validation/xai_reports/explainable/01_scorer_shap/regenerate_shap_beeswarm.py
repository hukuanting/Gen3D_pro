from __future__ import annotations

import sys
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.xai.common import XLOCK_FEATURE_NAMES


TASK_DIR = Path(__file__).resolve().parent
SHAP_VALUES = TASK_DIR / "shap_values.npy"
FEATURE_VALUES = TASK_DIR / "test_xlocks.npy"
OUT_MAIN = TASK_DIR / "shap_summary_beeswarm.png"
OUT_PUBLICATION = TASK_DIR / "shap_summary_beeswarm_publication.png"


def _squeeze_shap(values: np.ndarray) -> np.ndarray:
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.ndim != 2:
        raise ValueError(f"Expected SHAP values with shape [samples, features], got {values.shape}")
    return values


def _feature_color_values(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.full_like(values, 0.5, dtype=float)
    lo, hi = np.percentile(finite, [5, 95])
    if abs(hi - lo) < 1e-12:
        return np.full_like(values, 0.5, dtype=float)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def _beeswarm_offsets(x: np.ndarray, max_width: float = 0.10, bins: int = 30) -> np.ndarray:
    """Deterministic beeswarm-like vertical offsets based on local x-density."""
    if x.size == 0:
        return x
    finite = x[np.isfinite(x)]
    if finite.size == 0 or float(np.nanmax(finite) - np.nanmin(finite)) < 1e-12:
        order = np.arange(x.size)
        return ((order % 7) - 3) / 3 * max_width

    edges = np.linspace(float(np.nanmin(finite)), float(np.nanmax(finite)), bins + 1)
    bin_id = np.clip(np.digitize(x, edges) - 1, 0, bins - 1)
    offsets = np.zeros_like(x, dtype=float)
    for b in range(bins):
        idx = np.where(bin_id == b)[0]
        if idx.size == 0:
            continue
        local_order = idx[np.argsort(np.abs(x[idx]))]
        if idx.size == 1:
            offsets[local_order] = 0.0
            continue
        positions = np.linspace(-max_width, max_width, idx.size)
        # Alternate around zero so dense bins look like a compact swarm.
        alt = []
        mid = idx.size // 2
        for k in range(idx.size):
            step = (k + 1) // 2
            alt.append(mid + step if k % 2 else mid - step)
        alt = np.clip(alt, 0, idx.size - 1)
        offsets[local_order] = positions[alt]
    return offsets


def main() -> None:
    shap_values = _squeeze_shap(np.load(SHAP_VALUES))
    feature_values = np.load(FEATURE_VALUES)
    if feature_values.shape != shap_values.shape:
        raise ValueError(
            f"Feature values shape {feature_values.shape} does not match SHAP shape {shap_values.shape}"
        )

    mean_abs = np.nanmean(np.abs(shap_values), axis=0)
    top_n = min(20, shap_values.shape[1])
    feature_order = np.argsort(mean_abs)[-top_n:][::-1]

    cmap = LinearSegmentedColormap.from_list(
        "high_saturation_blue_red",
        ["#1261ff", "#7b2cff", "#ff1744"],
        N=256,
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(10.8, 8.2))

    y_labels = []
    for row, feature_idx in enumerate(feature_order):
        x = shap_values[:, feature_idx]
        raw_feature = feature_values[:, feature_idx]
        colors = _feature_color_values(raw_feature)
        y = np.full_like(x, top_n - 1 - row, dtype=float) + _beeswarm_offsets(x)
        ax.scatter(
            x,
            y,
            c=colors,
            cmap=cmap,
            vmin=0,
            vmax=1,
            s=24,
            alpha=0.88,
            linewidths=0.25,
            edgecolors="#202020",
        )
        y_labels.append(XLOCK_FEATURE_NAMES[feature_idx])

    ax.axvline(0, color="#2b2b2b", linewidth=1.0, alpha=0.75)
    ax.set_yticks(np.arange(top_n))
    ax.set_yticklabels(list(reversed(y_labels)))
    ax.set_xlabel("SHAP value impact on scorer output")
    ax.set_ylabel("Protein-site feature")
    ax.set_title("Scorer SHAP Beeswarm: Feature Impact Distribution", fontweight="bold", pad=14)
    ax.grid(axis="x", color="#d7d7d7", linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)

    mappable = plt.cm.ScalarMappable(cmap=cmap)
    mappable.set_array([])
    cbar = fig.colorbar(mappable, ax=ax, pad=0.02, fraction=0.035)
    cbar.set_label("Feature value", rotation=270, labelpad=16)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])

    fig.text(
        0.01,
        0.01,
        "Each point is one held-out site sample. Color encodes the normalized feature value.",
        fontsize=9,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT_MAIN, dpi=320, bbox_inches="tight")
    fig.savefig(OUT_PUBLICATION, dpi=320, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {OUT_MAIN}")
    print(f"Wrote {OUT_PUBLICATION}")


if __name__ == "__main__":
    main()
