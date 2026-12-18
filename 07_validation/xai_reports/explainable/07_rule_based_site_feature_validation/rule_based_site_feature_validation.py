from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.xai.common import XLOCK_FEATURE_NAMES


TASK_DIR = Path(__file__).resolve().parent
KD_RESULTS = ROOT / "explainable" / "04_kd_validation" / "kd_results.csv"
SHAP_VALUES = ROOT / "explainable" / "01_scorer_shap" / "shap_values.npy"
FIG_DIR = TASK_DIR / "figures"
TABLE_DIR = TASK_DIR / "tables"


RULE_FEATURES = {
    "charge": 20,
    "hydrophobicity": 21,
    "hbond_donor": 22,
    "hbond_acceptor": 23,
    "aromaticity": 24,
    "sasa_norm": 25,
    "surface_exposure": 26,
    "b_factor_norm": 27,
    "pocketness": 28,
    "planarity": 29,
    "linearity": 30,
    "curvature": 31,
    "density": 32,
}

PRIMARY_RULE_FEATURES = [
    "charge",
    "hydrophobicity",
    "hbond_donor",
    "hbond_acceptor",
    "aromaticity",
    "sasa_norm",
    "surface_exposure",
    "pocketness",
    "density",
]


def resolve_graph_path(value: object) -> Path | None:
    text = str(value or "").strip()
    if not text:
        return None
    path = Path(text)
    if path.exists():
        return path
    alt = ROOT / text
    if alt.exists():
        return alt
    graph_dir = ROOT.parents[1] / "03_training_data/finetune" / "graphs"
    local = graph_dir / path.name
    if local.exists():
        return local
    return None


def load_graph_features(graph_path: Path) -> dict[str, float]:
    graph = torch.load(graph_path, map_location="cpu")
    x_lock = graph.get("x_lock", graph.get("x"))
    if x_lock is None:
        raise ValueError(f"{graph_path} has no x_lock/x tensor")
    x = x_lock.detach().cpu().float().numpy()
    out: dict[str, float] = {"node_count": float(x.shape[0])}

    contact_mask = graph.get("node_contact_mask")
    if contact_mask is not None:
        mask = contact_mask.detach().cpu().numpy().astype(bool)
        mask = mask[: x.shape[0]]
    else:
        mask = np.zeros(x.shape[0], dtype=bool)
    non_mask = ~mask
    out["contact_node_count"] = float(mask.sum())
    out["contact_fraction"] = float(mask.mean()) if len(mask) else np.nan

    for name, idx in RULE_FEATURES.items():
        vals = x[:, idx]
        out[f"{name}_mean"] = float(np.nanmean(vals))
        out[f"{name}_std"] = float(np.nanstd(vals))
        if mask.any():
            out[f"{name}_contact_mean"] = float(np.nanmean(vals[mask]))
        else:
            out[f"{name}_contact_mean"] = np.nan
        if non_mask.any():
            out[f"{name}_noncontact_mean"] = float(np.nanmean(vals[non_mask]))
        else:
            out[f"{name}_noncontact_mean"] = np.nan
        out[f"{name}_contact_delta"] = out[f"{name}_contact_mean"] - out[f"{name}_noncontact_mean"]
    return out


def build_feature_table() -> pd.DataFrame:
    usecols = [
        "sample_id",
        "target_name",
        "graph_path_resolved",
        "graph_path",
        "kd_nm",
        "kd_pred_raw",
        "site_origin",
        "interface_residue_count",
        "patch_node_count",
    ]
    df = pd.read_csv(KD_RESULTS, usecols=lambda col: col in usecols)
    df["kd_nm"] = pd.to_numeric(df["kd_nm"], errors="coerce")
    df["kd_pred_raw"] = pd.to_numeric(df["kd_pred_raw"], errors="coerce")
    df = df[df["kd_nm"].notna() & df["kd_pred_raw"].notna()].copy()
    df["log10_kd"] = np.log10(np.clip(df["kd_nm"].astype(float), 1e-9, None))

    rows = []
    for row in df.to_dict("records"):
        path = resolve_graph_path(row.get("graph_path_resolved") or row.get("graph_path"))
        if path is None:
            continue
        try:
            features = load_graph_features(path)
        except Exception as exc:
            print(f"[warn] failed graph {path}: {exc}")
            continue
        rows.append({**row, "graph_path_used": str(path), **features})
    return pd.DataFrame(rows)


def correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    outputs = {
        "experimental_log10_kd": "log10_kd",
        "model_kd_raw": "kd_pred_raw",
    }
    feature_cols = []
    for name in PRIMARY_RULE_FEATURES:
        feature_cols.extend([f"{name}_mean", f"{name}_contact_mean", f"{name}_contact_delta"])

    for feature in feature_cols:
        for output_name, output_col in outputs.items():
            sub = df[[feature, output_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(sub) < 5:
                continue
            pear = pearsonr(sub[feature], sub[output_col]).statistic
            spear = spearmanr(sub[feature], sub[output_col]).statistic
            rows.append(
                {
                    "feature": feature,
                    "output": output_name,
                    "n": int(len(sub)),
                    "pearson": float(pear),
                    "spearman": float(spear),
                    "abs_spearman": float(abs(spear)),
                }
            )
    return pd.DataFrame(rows).sort_values(["output", "abs_spearman"], ascending=[True, False])


def shap_alignment_table(corr: pd.DataFrame) -> pd.DataFrame:
    if not SHAP_VALUES.exists():
        return pd.DataFrame()
    shap = np.load(SHAP_VALUES)
    if shap.ndim > 2:
        shap = np.squeeze(shap)
    mean_abs = np.abs(shap).mean(axis=0)
    shap_rows = []
    for feature, idx in RULE_FEATURES.items():
        shap_rows.append(
            {
                "rule_feature": feature,
                "xlock_feature_name": XLOCK_FEATURE_NAMES[idx],
                "mean_abs_shap": float(mean_abs[idx]),
            }
        )
    shap_df = pd.DataFrame(shap_rows)
    model_corr = corr[corr["output"] == "model_kd_raw"].copy()
    model_corr["rule_feature"] = model_corr["feature"].str.replace("_mean", "", regex=False)
    model_corr = model_corr[model_corr["feature"].str.endswith("_mean")]
    return shap_df.merge(
        model_corr[["rule_feature", "spearman", "abs_spearman"]],
        on="rule_feature",
        how="left",
    ).sort_values("mean_abs_shap", ascending=False)


def plot_corr_heatmap(corr: pd.DataFrame) -> None:
    selected = corr[corr["feature"].str.endswith("_mean")].copy()
    pivot = selected.pivot(index="feature", columns="output", values="spearman").loc[
        [f"{name}_mean" for name in PRIMARY_RULE_FEATURES]
    ]
    fig, ax = plt.subplots(figsize=(7, 6.5))
    im = ax.imshow(pivot.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(["Experimental\nlog10(KD)", "Model\nKD raw"], rotation=0)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([idx.replace("_mean", "") for idx in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Rule-Based Protein-Site Features vs KD Signals", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("Spearman correlation")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rule_feature_correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_contact_delta(df: pd.DataFrame) -> None:
    features = PRIMARY_RULE_FEATURES
    means = []
    sems = []
    for name in features:
        vals = df[f"{name}_contact_delta"].replace([np.inf, -np.inf], np.nan).dropna().values
        means.append(float(np.mean(vals)))
        sems.append(float(np.std(vals) / np.sqrt(max(len(vals), 1))))
    x = np.arange(len(features))
    colors = ["#E84B3C" if v >= 0 else "#3A7EBD" for v in means]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x, means, yerr=sems, color=colors, edgecolor="#222222", linewidth=0.35, capsize=3)
    ax.axhline(0, color="#222222", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(features, rotation=45, ha="right")
    ax.set_ylabel("Contact mean - non-contact mean")
    ax.set_title("Rule-Based Feature Shift at Contact Nodes", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "contact_vs_noncontact_rule_feature_shift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_top_scatter(df: pd.DataFrame, corr: pd.DataFrame) -> None:
    top = corr[(corr["output"] == "model_kd_raw") & corr["feature"].str.endswith("_mean")].head(4)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, (_, row) in zip(axes.flat, top.iterrows()):
        feature = row["feature"]
        ax.scatter(df[feature], df["kd_pred_raw"], s=15, alpha=0.65, color="#2E86AB", edgecolors="none")
        ax.set_xlabel(feature.replace("_mean", ""))
        ax.set_ylabel("Model KD raw")
        ax.set_title(f"Spearman={row['spearman']:.3f}", fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Top Rule-Based Feature Associations with Model Output", fontweight="bold")
    fig.savefig(FIG_DIR / "top_rule_features_vs_model_output.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_shap_alignment(alignment: pd.DataFrame) -> None:
    if alignment.empty:
        return
    data = alignment.head(9).copy()
    x = np.arange(len(data))
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(x - 0.18, data["mean_abs_shap"], width=0.36, color="#E84B3C", label="Mean |SHAP|")
    ax1.set_ylabel("Mean |SHAP attribution|")
    ax2 = ax1.twinx()
    ax2.bar(x + 0.18, data["abs_spearman"].fillna(0), width=0.36, color="#3A7EBD", label="|Spearman| vs model KD")
    ax2.set_ylabel("|Spearman correlation|")
    ax1.set_xticks(x)
    ax1.set_xticklabels(data["rule_feature"], rotation=45, ha="right")
    ax1.set_title("SHAP Importance vs Rule-Based Correlation", fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right")
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "shap_rule_feature_alignment.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(df: pd.DataFrame, corr: pd.DataFrame, alignment: pd.DataFrame) -> None:
    top_model = corr[(corr["output"] == "model_kd_raw") & corr["feature"].str.endswith("_mean")].head(5)
    top_exp = corr[(corr["output"] == "experimental_log10_kd") & corr["feature"].str.endswith("_mean")].head(5)
    lines = [
        "# Rule-Based Protein-Site Feature Validation Report",
        "",
        "## Biological Question",
        "Do model outputs align with interpretable protein-site rules such as charge, hydrophobicity, hydrogen-bond potential, SASA, pocketness, and local density?",
        "",
        "This analysis intentionally focuses on protein residue/site biology rather than DNA GC content or G-quadruplex rules, because the model is a general DNA aptamer model and thrombin is only a test target.",
        "",
        "## Dataset",
        f"- Samples analyzed: {len(df)}",
        f"- Targets represented: {df['target_name'].nunique()}",
        "- Source: `explainable/KD/tables/kd_results.csv` plus per-site graph `x_lock` tensors",
        "",
        "## Top Rule Features vs Model KD Output",
        "| Feature | Spearman | Pearson | n |",
        "|---|---:|---:|---:|",
    ]
    for _, row in top_model.iterrows():
        lines.append(f"| {row['feature']} | {row['spearman']:.3f} | {row['pearson']:.3f} | {int(row['n'])} |")
    lines.extend(["", "## Top Rule Features vs Experimental log10(KD)", "| Feature | Spearman | Pearson | n |", "|---|---:|---:|---:|"])
    for _, row in top_exp.iterrows():
        lines.append(f"| {row['feature']} | {row['spearman']:.3f} | {row['pearson']:.3f} | {int(row['n'])} |")
    lines.extend(
        [
            "",
            "## SHAP Alignment",
            "SHAP feature attribution and rule-feature correlations are complementary. SHAP asks which x_lock features move the scorer; correlation asks whether graph-level biology varies with KD/model output.",
        ]
    )
    if not alignment.empty:
        lines.extend(["", "| Rule feature | Mean |SHAP| | |Spearman| vs model KD |", "|---|---:|---:|"])
        for _, row in alignment.head(8).iterrows():
            lines.append(
                f"| {row['rule_feature']} | {row['mean_abs_shap']:.4f} | "
                f"{0.0 if pd.isna(row['abs_spearman']) else row['abs_spearman']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Generated Figures",
            "- `figures/rule_feature_correlation_heatmap.png`",
            "- `figures/contact_vs_noncontact_rule_feature_shift.png`",
            "- `figures/top_rule_features_vs_model_output.png`",
            "- `figures/shap_rule_feature_alignment.png`",
            "",
            "## Interpretation",
            "A useful model should show some relationship to protein-site rules, but should not be reduced to one simple rule. Strong correlations are interpretable evidence; overly dominant single-feature correlations are potential shortcut risks.",
        ]
    )
    (TASK_DIR / "Task_Report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})

    features = build_feature_table()
    features.to_csv(TABLE_DIR / "site_rule_features.csv", index=False)

    corr = correlation_table(features)
    corr.to_csv(TABLE_DIR / "rule_feature_correlations.csv", index=False)

    alignment = shap_alignment_table(corr)
    if not alignment.empty:
        alignment.to_csv(TABLE_DIR / "shap_rule_feature_alignment.csv", index=False)

    plot_corr_heatmap(corr)
    plot_contact_delta(features)
    plot_top_scatter(features, corr)
    plot_shap_alignment(alignment)
    write_report(features, corr, alignment)

    summary = {
        "n_samples": int(len(features)),
        "n_targets": int(features["target_name"].nunique()),
        "top_model_correlations": corr[(corr["output"] == "model_kd_raw") & corr["feature"].str.endswith("_mean")]
        .head(5)
        .to_dict(orient="records"),
    }
    (TASK_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
