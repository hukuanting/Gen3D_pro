from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CSV_PATH = Path('run_ppt_paper_exact\aptamer_organ_residual_concentration_matrix_60min.csv')
OUTPUT_PATH = Path(r"c:\Users\User\Desktop\PK\run_ppt_paper_exact\confusion_matrix_60min.png")

# Single-hue palette plus robust scaling makes the matrix easier to read in slides.
CMAP = "Blues"
LOWER_PERCENTILE = 5.0
UPPER_PERCENTILE = 95.0
FIGSIZE = (15, 8.5)
DPI = 220


def build_display_matrix(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    log_values = np.log1p(np.clip(values, 0.0, None))
    vmin = float(np.percentile(log_values, LOWER_PERCENTILE))
    vmax = float(np.percentile(log_values, UPPER_PERCENTILE))
    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-6
    clipped = np.clip(log_values, vmin, vmax)
    return clipped, vmin, vmax


def format_cell_value(val: float) -> str:
    if val >= 100:
        return f"{val:.0f}"
    if val >= 10:
        return f"{val:.1f}"
    return f"{val:.2f}"


def main() -> None:
    df = pd.read_csv(CSV_PATH).set_index("seq_id")
    values = df.to_numpy(dtype=float)
    display_values, vmin, vmax = build_display_matrix(values)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    im = ax.imshow(
        display_values,
        aspect="auto",
        cmap=CMAP,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    ax.set_xticks(np.arange(len(df.columns)))
    ax.set_xticklabels(df.columns, rotation=35, ha="right", fontsize=12)
    ax.set_yticks(np.arange(len(df.index)))
    ax.set_yticklabels(df.index, fontsize=12)
    ax.set_xlabel("Organ", fontsize=16)
    ax.set_ylabel("Aptamer", fontsize=16)
    ax.set_title("Aptamer-Organ Residual Concentration Matrix (60 min)", fontsize=18, pad=12)

    midpoint = 0.5 * (vmin + vmax)
    for i in range(len(df.index)):
        for j in range(len(df.columns)):
            val = values[i, j]
            color = "white" if display_values[i, j] >= midpoint else "black"
            ax.text(j, i, format_cell_value(val), ha="center", va="center", fontsize=9, color=color)

    cbar = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("log1p-scaled concentration with percentile clipping", fontsize=13)
    cbar.ax.tick_params(labelsize=11)

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=DPI, bbox_inches="tight")
    print(f"Saved confusion matrix to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
