"""Renderers for Figure 2: multi-factor residue ablation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.xai.visualization.style import save_figure, set_publication_style, significance_label

FEATURE_LABELS = {
    "charge": "Charge",
    "sasa": "SASA",
    "surface_exposure": "Surface Exposure",
    "pocketness": "Pocketness",
    "curvature": "Curvature",
    "hydrophobicity": "Hydrophobicity",
    "h_bond_donor": "H-bond Donor",
    "min_dist_to_contact": "Residue-DNA Distance",
}

RESIDUE_CLASS_ORDER = [
    "Positively\nCharged",
    "Negatively\nCharged",
    "Aromatic",
    "Hydrophobic",
    "Polar\n/ Other",
]
RESIDUE_CLASS_PALETTE = {
    "Positively\nCharged": "#d64c4c",
    "Negatively\nCharged": "#4c6cd6",
    "Aromatic": "#e8a838",
    "Hydrophobic": "#7db87d",
    "Polar\n/ Other": "#a0a0a0",
}


def classify_residue(aa_name: str) -> str:
    """Map amino-acid name to a physicochemical class for Panel C."""
    aa = str(aa_name or "").upper()
    if aa in {"ARG", "LYS", "HIS"}:
        return "Positively\nCharged"
    if aa in {"ASP", "GLU"}:
        return "Negatively\nCharged"
    if aa in {"PHE", "TRP", "TYR"}:
        return "Aromatic"
    if aa in {"ALA", "VAL", "ILE", "LEU", "MET", "PRO"}:
        return "Hydrophobic"
    return "Polar\n/ Other"


def _lowess_or_linear(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return smoothed xy pairs for Panel A."""
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess  # type: ignore

        return lowess(ys, xs, frac=0.3)
    except Exception:
        if len(xs) < 2:
            return np.column_stack([xs, ys])
        coeff = np.polyfit(xs, ys, deg=1)
        return np.column_stack([xs, np.polyval(coeff, xs)])


def render_ablation_figures(
    ablation_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    """Render Figure 2 panels and save both PDF/PNG."""
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_publication_style()
    written: list[Path] = []

    df_clean = ablation_df.dropna(subset=["min_dist_to_contact", "max_delta"]).copy()
    if df_clean.empty:
        raise RuntimeError("No clean ablation rows available for rendering.")

    fig, ax = plt.subplots(figsize=(8, 6))
    charge_vals = df_clean["charge"].astype(float).to_numpy()
    if np.nanmin(charge_vals) < 0 < np.nanmax(charge_vals):
        norm = mcolors.TwoSlopeNorm(vmin=float(np.nanmin(charge_vals)), vcenter=0.0, vmax=float(np.nanmax(charge_vals)))
    else:
        norm = mcolors.Normalize(vmin=float(np.nanmin(charge_vals)), vmax=float(np.nanmax(charge_vals)))
    sc = ax.scatter(
        df_clean["min_dist_to_contact"],
        df_clean["max_delta"],
        c=charge_vals,
        norm=norm,
        cmap=plt.cm.coolwarm,
        alpha=0.3,
        s=10,
    )
    smooth = _lowess_or_linear(
        df_clean["min_dist_to_contact"].astype(float).to_numpy(),
        df_clean["max_delta"].astype(float).to_numpy(),
    )
    ax.plot(smooth[:, 0], smooth[:, 1], "k-", linewidth=2.5, label="LOWESS trend")
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Residue Charge", fontsize=10)
    ax.set_xlabel("Residue-to-DNA Distance (A)", fontsize=12)
    ax.set_ylabel("Max |Delta P(base)|", fontsize=12)
    ax.set_title(
        "Residue-DNA Distance",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(fontsize=10)
    fig.tight_layout()
    written.extend(save_figure(fig, out_dir / "fig2_panelA_spatial"))

    sorted_corr = corr_df.reindex(FEATURE_LABELS.keys()).dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#d64c4c" if r > 0 else "#4c6cd6" for r in sorted_corr["spearman_r"]]
    bars = ax.barh(
        [FEATURE_LABELS[f] for f in sorted_corr.index],
        sorted_corr["spearman_r"],
        color=colors,
        edgecolor="white",
        height=0.65,
    )
    for i, (_feat, row_data) in enumerate(sorted_corr.iterrows()):
        sig = significance_label(float(row_data["p_value"]))
        x = float(row_data["spearman_r"])
        offset = 0.005 if x >= 0 else -0.005
        ax.text(x + offset, i, sig, va="center", ha="left" if x >= 0 else "right", fontsize=10)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Spearman rho", fontsize=12)
    ax.set_title(
        "Ablation Drivers",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    written.extend(save_figure(fig, out_dir / "fig2_panelB_spearman"))

    if "residue_class" not in df_clean.columns:
        df_clean["residue_class"] = df_clean["aa_name"].map(classify_residue)
    plot_df = df_clean[df_clean["residue_class"].isin(RESIDUE_CLASS_ORDER)].copy()
    fig, ax = plt.subplots(figsize=(9, 5))
    try:
        import seaborn as sns  # type: ignore

        sns.boxplot(
            data=plot_df,
            x="residue_class",
            y="max_delta",
            hue="residue_class",
            order=RESIDUE_CLASS_ORDER,
            hue_order=RESIDUE_CLASS_ORDER,
            palette=RESIDUE_CLASS_PALETTE,
            showfliers=False,
            linewidth=1.5,
            legend=False,
            ax=ax,
        )
        sns.stripplot(
            data=plot_df,
            x="residue_class",
            y="max_delta",
            order=RESIDUE_CLASS_ORDER,
            color="k",
            alpha=0.08,
            size=2,
            ax=ax,
        )
    except Exception:
        values = [plot_df.loc[plot_df["residue_class"].eq(cls), "max_delta"].dropna().to_numpy() for cls in RESIDUE_CLASS_ORDER]
        ax.boxplot(values, labels=RESIDUE_CLASS_ORDER, showfliers=False)
        rng = np.random.default_rng(42)
        for i, vals in enumerate(values, start=1):
            ax.scatter(rng.normal(loc=i, scale=0.035, size=len(vals)), vals, color="k", alpha=0.08, s=8)
    ax.set_xlabel("Residue Physicochemical Class", fontsize=12)
    ax.set_ylabel("Max |Delta P(base)|", fontsize=12)
    ax.set_title(
        "Residue Class Impact",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    written.extend(save_figure(fig, out_dir / "fig2_panelC_residue_class"))
    return written
