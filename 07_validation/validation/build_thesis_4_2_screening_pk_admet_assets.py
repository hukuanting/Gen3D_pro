from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "09_publication/thesis_assets" / "section_4_2_screening_pk_admet"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
LATEX_DIR = OUT_DIR / "latex"

FINAL_REPORT = ROOT / "06_inference/outputs" / "final_screening_results" / "FINAL_DRUG_CANDIDATES_REPORT.csv"
ALL_SITE_SUMMARY = ROOT / "06_inference/outputs" / "ui_design" / "ALL_SITES" / "all_site_summary.json"
TOP_ALL_SITES = ROOT / "06_inference/outputs" / "ui_design" / "ALL_SITES" / "top_candidates_all_sites.csv"

ADMET_BASE = ROOT / "06_inference/outputs" / "ui_admet" / "baseline"
ADMET_MOD = ROOT / "06_inference/outputs" / "ui_admet" / "modified"


PALETTE = {
    "dark": "#1f2a44",
    "blue": "#2f6f9f",
    "teal": "#2a9d8f",
    "green": "#7aa95c",
    "orange": "#e9a03a",
    "red": "#d95f59",
    "gray": "#6c757d",
    "light": "#eef2f4",
}


def ensure_dirs() -> None:
    for path in [FIG_DIR, TABLE_DIR, LATEX_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def configure_matplotlib() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: Any, stem: str) -> None:
    png = FIG_DIR / f"{stem}.png"
    pdf = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")


def wrap_label(text: str, width: int = 28) -> str:
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False))


def format_fold(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    return f"{value:.2f}x"


def plot_screening_funnel(summary: dict[str, Any], top_count: int, final_count: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    per_site = summary.get("per_site_generation", [])
    raw_total = int(sum(site.get("raw_candidate_count", 0) for site in per_site))
    retained_total = int(sum(site.get("retained_candidate_count", 0) for site in per_site))
    deduped = int(summary.get("deduped_candidate_count", retained_total or top_count))
    target_min = summary.get("target_min_len", "?")
    target_max = summary.get("target_max_len", "?")
    site_ids = ", ".join(summary.get("site_ids", [])) or "binding sites"

    boxes = [
        ("Target structure input", f"2-site design window: {site_ids}"),
        ("Site-level generation", f"{raw_total:,} raw sequences"),
        ("Length-constrained pool", f"{retained_total:,} sequences ({target_min}-{target_max} nt)"),
        ("Deduplicated all-site pool", f"{deduped:,} unique sequences"),
        ("PK/ADMET simulation set", f"Top {top_count:,} design outputs"),
        ("Final multi-criteria report", f"{final_count:,} candidate sequences"),
    ]

    fig, ax = plt.subplots(figsize=(7.3, 6.4), constrained_layout=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    y_positions = np.linspace(0.88, 0.12, len(boxes))
    box_h = 0.105
    box_w = 0.68
    x0 = 0.16
    colors = [PALETTE["dark"], PALETTE["blue"], PALETTE["teal"], PALETTE["green"], PALETTE["orange"], PALETTE["red"]]
    for idx, ((title, subtitle), y, color) in enumerate(zip(boxes, y_positions, colors)):
        patch = FancyBboxPatch(
            (x0, y - box_h / 2),
            box_w,
            box_h,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            linewidth=1.1,
            edgecolor=color,
            facecolor=color,
            alpha=0.96,
        )
        ax.add_patch(patch)
        ax.text(x0 + 0.03, y + 0.018, title, ha="left", va="center", color="white", weight="bold", fontsize=10.5)
        ax.text(x0 + 0.03, y - 0.022, subtitle, ha="left", va="center", color="white", fontsize=9.3)
        if idx < len(boxes) - 1:
            ax.annotate(
                "",
                xy=(0.5, y_positions[idx + 1] + box_h / 2 + 0.006),
                xytext=(0.5, y - box_h / 2 - 0.006),
                arrowprops=dict(arrowstyle="-|>", color="#3a3a3a", lw=1.2),
            )

    if per_site:
        side_text = "\n".join(
            f"{site.get('site_id', 'site')}: {site.get('raw_candidate_count', 0)} -> {site.get('retained_candidate_count', 0)}"
            for site in per_site
        )
        ax.text(
            0.87,
            0.69,
            "Per-site\nraw -> retained\n" + side_text,
            ha="left",
            va="center",
            fontsize=8.5,
            color=PALETTE["dark"],
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#c7ccd1", linewidth=0.9),
        )

    ax.set_title("Computational Screening Workflow", loc="left", weight="bold")
    save_figure(fig, "res_fig_4_2_screening_funnel")
    plt.close(fig)


def plot_final_candidate_profiles(final_df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    df = final_df.sort_values("composite_score", ascending=True).copy()
    df["label"] = df["candidate_id"].map(lambda x: f"C{x}")

    fig = plt.figure(figsize=(8.2, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.18])
    ax_bar = fig.add_subplot(gs[0])
    ax_heat = fig.add_subplot(gs[1])

    y = np.arange(len(df))
    ax_bar.barh(y, df["composite_score"], color=[PALETTE["green"], PALETTE["teal"], PALETTE["blue"]][: len(df)], height=0.58)
    ax_bar.set_yticks(y, df["label"])
    ax_bar.set_xlabel("Composite screening score")
    ax_bar.set_xlim(0, max(0.9, df["composite_score"].max() * 1.14))
    ax_bar.grid(axis="x", alpha=0.24)
    ax_bar.set_title("Final Candidate Ranking", loc="left", weight="bold")
    for yi, row in enumerate(df.itertuples()):
        annotation = f"Kd={row.pred_kd_nm:.2f} nM | contacts={int(row.contacts)} | HB={int(row.hbond_count)}"
        ax_bar.text(row.composite_score + 0.012, yi, annotation, va="center", fontsize=8.5, color=PALETTE["dark"])

    heat_cols = [
        ("norm_kd", "Affinity"),
        ("norm_folding", "Folding"),
        ("norm_spec", "Specificity"),
        ("norm_end_prot", "End protection"),
    ]
    hdf = final_df.sort_values("composite_score", ascending=False).copy()
    matrix = hdf[[col for col, _ in heat_cols]].to_numpy(dtype=float)
    im = ax_heat.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax_heat.set_xticks(np.arange(len(heat_cols)), [label for _, label in heat_cols])
    ax_heat.set_yticks(np.arange(len(hdf)), [f"C{x}" for x in hdf["candidate_id"]])
    ax_heat.set_title("Normalized Selection Criteria", loc="left", weight="bold")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            text_color = "white" if matrix[i, j] >= 0.82 else "#0b1f33"
            ax_heat.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8.4, color=text_color)
    cbar = fig.colorbar(im, ax=ax_heat, shrink=0.88, pad=0.02)
    cbar.set_label("Normalized score")

    save_figure(fig, "res_fig_4_2_final_candidate_profiles")
    plt.close(fig)


def plot_pk_parameter_shift(pk_base: pd.DataFrame, pk_mod: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    merged = pk_base.merge(pk_mod, on="seq_id", suffixes=("_base", "_mod"))
    metrics = [
        ("Vd_L", "Vd"),
        ("k_deg_h", "kdeg"),
        ("bioavailability_F", "F"),
        ("ka_h", "ka"),
    ]
    rng = np.random.default_rng(19)

    fig, ax = plt.subplots(figsize=(7.5, 4.3), constrained_layout=True)
    for i, (col, label) in enumerate(metrics):
        ratios = merged[f"{col}_mod"] / merged[f"{col}_base"]
        log2_ratios = np.log2(ratios.astype(float))
        jitter = rng.normal(0, 0.035, size=len(log2_ratios))
        ax.scatter(np.full(len(log2_ratios), i) + jitter, log2_ratios, s=42, alpha=0.72, color=PALETTE["blue"], edgecolor="white", linewidth=0.5)
        median = float(np.median(log2_ratios))
        ax.plot([i - 0.24, i + 0.24], [median, median], color=PALETTE["orange"], lw=3.0, solid_capstyle="round")
        ax.text(i, median + 0.25, format_fold(float(np.median(ratios))), ha="center", va="center", fontsize=8.6, color=PALETTE["dark"])

    ax.axhline(0, color="#333333", lw=0.9, linestyle="--", alpha=0.65)
    ax.set_xticks(np.arange(len(metrics)), [label for _, label in metrics])
    ax.set_ylabel("log2(modified / baseline)")
    ax.set_title("Modification-Induced PK Parameter Shifts", loc="left", weight="bold")
    ax.grid(axis="y", alpha=0.24)
    ax.set_ylim(-4.25, 1.55)
    save_figure(fig, "res_fig_4_3_pk_parameter_shift")
    plt.close(fig)


def plot_admet_ranking(ranked_base: pd.DataFrame, ranked_mod: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    merged = ranked_base.merge(ranked_mod, on="seq_id", suffixes=("_base", "_mod"))
    merged = merged.sort_values("rank_mod")

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), constrained_layout=True)

    ax = axes[0]
    x = np.arange(len(merged))
    width = 0.38
    ax.bar(x - width / 2, merged["composite_score_base"], width, label="Baseline", color="#b9c2cc")
    ax.bar(x + width / 2, merged["composite_score_mod"], width, label="Modified", color=PALETTE["teal"])
    ax.set_xticks(x, merged["seq_id"], rotation=45, ha="right")
    ax.set_ylabel("Composite score")
    ax.set_title("ADMET Composite Ranking", loc="left", weight="bold")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)

    ax = axes[1]
    top = merged.head(5).copy()
    x2 = np.arange(len(top))
    w2 = 0.25
    ax.bar(x2 - w2, top["tumor_auc_suv_h_mod"], w2, label="Tumor", color=PALETTE["red"])
    ax.bar(x2, top["kidney_auc_suv_h_mod"], w2, label="Kidney", color=PALETTE["blue"])
    ax.bar(x2 + w2, top["liver_auc_suv_h_mod"], w2, label="Liver", color=PALETTE["green"])
    ax.set_xticks(x2, top["seq_id"], rotation=45, ha="right")
    ax.set_ylabel("AUC (SUV*h, 0-1 h)")
    ax.set_title("Top Modified Candidate Organ AUC", loc="left", weight="bold")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, ncols=3, loc="upper right")

    save_figure(fig, "res_fig_4_3_admet_ranking")
    plt.close(fig)


def plot_organ_fold_change_heatmap(
    matrix_base: pd.DataFrame,
    matrix_mod: pd.DataFrame,
    ranked_base: pd.DataFrame,
    ranked_mod: pd.DataFrame,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    selected_organs = ["tumor", "kidney", "liver", "lung", "spleen", "heart", "pancreas", "bone", "muscle"]
    merged = matrix_base.merge(matrix_mod, on=["seq_id", "organ"], suffixes=("_base", "_mod"))
    merged["log2_fc"] = np.log2((merged["auc_value_mod"].astype(float) + 1e-12) / (merged["auc_value_base"].astype(float) + 1e-12))
    pivot = merged[merged["organ"].isin(selected_organs)].pivot(index="seq_id", columns="organ", values="log2_fc")

    bladder = ranked_base[["seq_id", "bladder_amount_auc_h"]].merge(
        ranked_mod[["seq_id", "bladder_amount_auc_h"]], on="seq_id", suffixes=("_base", "_mod")
    )
    bladder["bladder burden"] = np.log2((bladder["bladder_amount_auc_h_mod"] + 1e-12) / (bladder["bladder_amount_auc_h_base"] + 1e-12))
    pivot = pivot.merge(bladder[["seq_id", "bladder burden"]], left_index=True, right_on="seq_id").set_index("seq_id")

    order = ranked_mod.sort_values("rank")["seq_id"].tolist()
    cols = selected_organs + ["bladder burden"]
    pivot = pivot.reindex(order)[cols]
    matrix = pivot.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
    norm = TwoSlopeNorm(vmin=-6.2, vcenter=0.0, vmax=2.5)
    im = ax.imshow(matrix, cmap="RdBu_r", norm=norm, aspect="auto")
    ax.set_xticks(np.arange(len(cols)), [c.replace("_", " ").title() for c in cols], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)), pivot.index.tolist())
    ax.set_title("Organ-Level AUC Fold-Change After Modification", loc="left", weight="bold")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            color = "white" if abs(val) > 2.1 else "#17202a"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7.2, color=color)
    cbar = fig.colorbar(im, ax=ax, pad=0.015)
    cbar.set_label("log2(modified / baseline)")
    save_figure(fig, "res_fig_4_3_organ_auc_fold_change")
    plt.close(fig)


def plot_tumor_kidney_scatter(ranked_base: pd.DataFrame, ranked_mod: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    merged = ranked_base.merge(ranked_mod, on="seq_id", suffixes=("_base", "_mod"))
    merged = merged.sort_values("rank_mod")

    fig, ax = plt.subplots(figsize=(6.6, 5.2), constrained_layout=True)
    max_axis = float(max(merged["kidney_auc_suv_h_mod"].max(), merged["tumor_auc_suv_h_mod"].max()) * 1.08)
    ax.plot([0, max_axis], [0, max_axis], color="#8a8f98", lw=1.0, linestyle="--", label="Tumor = kidney")
    for row in merged.itertuples():
        ax.annotate(
            "",
            xy=(row.kidney_auc_suv_h_mod, row.tumor_auc_suv_h_mod),
            xytext=(row.kidney_auc_suv_h_base, row.tumor_auc_suv_h_base),
            arrowprops=dict(arrowstyle="->", color="#7a8794", lw=0.9, alpha=0.68),
        )
    ax.scatter(merged["kidney_auc_suv_h_base"], merged["tumor_auc_suv_h_base"], s=42, color="#c4cbd4", edgecolor="#4f5965", label="Baseline", zorder=3)
    ax.scatter(
        merged["kidney_auc_suv_h_mod"],
        merged["tumor_auc_suv_h_mod"],
        s=54,
        color=PALETTE["teal"],
        edgecolor="white",
        linewidth=0.7,
        label="Modified",
        zorder=4,
    )
    label_offsets = {
        0: (0.020, 0.035),
        1: (-0.090, 0.025),
        2: (0.020, -0.035),
    }
    for idx, row in enumerate(merged.head(3).itertuples()):
        dx, dy = label_offsets[idx]
        ax.text(row.kidney_auc_suv_h_mod + dx, row.tumor_auc_suv_h_mod + dy, row.seq_id, fontsize=8.3, color=PALETTE["dark"])
    ax.set_xlabel("Kidney AUC (SUV*h, 0-1 h)")
    ax.set_ylabel("Tumor AUC (SUV*h, 0-1 h)")
    ax.set_xlim(0, max_axis)
    ax.set_ylim(0, max_axis)
    ax.set_title("Target Exposure Versus Kidney Exposure", loc="left", weight="bold")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="upper left")
    save_figure(fig, "res_fig_4_3_tumor_kidney_exposure")
    plt.close(fig)


def build_summary_tables(
    final_df: pd.DataFrame,
    ranked_base: pd.DataFrame,
    ranked_mod: pd.DataFrame,
    pk_base: pd.DataFrame,
    pk_mod: pd.DataFrame,
    bio_base: pd.DataFrame,
    bio_mod: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    final_cols = [
        "candidate_id",
        "sequence",
        "length",
        "pred_kd_nm",
        "specificity_dist",
        "folding_ratio",
        "contacts",
        "hbond_count",
        "binding_energy_kcal",
        "rmsd_drift",
        "md_status",
        "renal_risk",
        "pk_suggestion",
        "composite_score",
    ]
    final_summary = final_df[final_cols].copy()
    final_summary.to_csv(TABLE_DIR / "final_candidate_summary.csv", index=False, encoding="utf-8-sig")

    admet = ranked_base.merge(ranked_mod, on="seq_id", suffixes=("_base", "_mod"))
    pk = pk_base.merge(pk_mod, on="seq_id", suffixes=("_base", "_mod"))
    bio = bio_base.merge(bio_mod, on="seq_id", suffixes=("_base", "_mod"))
    admet = admet.merge(pk, on="seq_id").merge(
        bio[
            [
                "seq_id",
                "molecular_weight_Da_base",
                "molecular_weight_Da_mod",
                "hydrodynamic_radius_nm_base",
                "hydrodynamic_radius_nm_mod",
                "nuclease_stability_score_base",
                "nuclease_stability_score_mod",
            ]
        ],
        on="seq_id",
    )
    admet["score_fold_change"] = admet["composite_score_mod"] / admet["composite_score_base"]
    admet["tumor_auc_fold_change"] = admet["tumor_auc_suv_h_mod"] / admet["tumor_auc_suv_h_base"]
    admet["kidney_auc_fold_change"] = admet["kidney_auc_suv_h_mod"] / admet["kidney_auc_suv_h_base"]
    admet["liver_auc_fold_change"] = admet["liver_auc_suv_h_mod"] / admet["liver_auc_suv_h_base"]
    admet["bladder_auc_fold_change"] = admet["bladder_amount_auc_h_mod"] / admet["bladder_amount_auc_h_base"]
    admet["kdeg_fold_change"] = admet["k_deg_h_mod"] / admet["k_deg_h_base"]
    admet["vd_fold_change"] = admet["Vd_L_mod"] / admet["Vd_L_base"]
    admet["ka_fold_change"] = admet["ka_h_mod"] / admet["ka_h_base"]
    admet = admet.sort_values("rank_mod")
    admet.to_csv(TABLE_DIR / "pk_admet_paired_summary.csv", index=False, encoding="utf-8-sig")
    return final_summary, admet


def pct_change_text(fold: float) -> str:
    pct = (fold - 1.0) * 100.0
    sign = "增加" if pct >= 0 else "下降"
    return f"{sign} {abs(pct):.1f}%"


def write_results_text(
    summary: dict[str, Any],
    top_count: int,
    final_summary: pd.DataFrame,
    admet: pd.DataFrame,
    ranked_base: pd.DataFrame,
    ranked_mod: pd.DataFrame,
    pk_base: pd.DataFrame,
    pk_mod: pd.DataFrame,
    bio_base: pd.DataFrame,
    bio_mod: pd.DataFrame,
) -> None:
    per_site = summary.get("per_site_generation", [])
    raw_total = int(sum(site.get("raw_candidate_count", 0) for site in per_site))
    retained_total = int(sum(site.get("retained_candidate_count", 0) for site in per_site))
    deduped = int(summary.get("deduped_candidate_count", retained_total))
    target_min = summary.get("target_min_len", "?")
    target_max = summary.get("target_max_len", "?")

    final_count = len(final_summary)
    kd_min = final_summary["pred_kd_nm"].min()
    kd_max = final_summary["pred_kd_nm"].max()
    comp_min = final_summary["composite_score"].min()
    comp_max = final_summary["composite_score"].max()
    spec_min = final_summary["specificity_dist"].min()
    spec_max = final_summary["specificity_dist"].max()
    length_min = int(final_summary["length"].min())
    length_max = int(final_summary["length"].max())
    renal_risks = ", ".join(sorted(final_summary["renal_risk"].astype(str).unique()))
    pk_suggestions = "; ".join(sorted(final_summary["pk_suggestion"].astype(str).unique()))
    md_statuses = ", ".join(sorted(final_summary["md_status"].astype(str).unique()))

    score_fold_mean = float((admet["composite_score_mod"] / admet["composite_score_base"]).mean())
    tumor_fold_mean = float(admet["tumor_auc_fold_change"].mean())
    kidney_fold_mean = float(admet["kidney_auc_fold_change"].mean())
    liver_fold_mean = float(admet["liver_auc_fold_change"].mean())
    bladder_fold_mean = float(admet["bladder_auc_fold_change"].mean())
    tumor_kidney_base = float((admet["tumor_auc_suv_h_base"] / admet["kidney_auc_suv_h_base"]).mean())
    tumor_kidney_mod = float((admet["tumor_auc_suv_h_mod"] / admet["kidney_auc_suv_h_mod"]).mean())

    top_base = ranked_base.sort_values("rank").iloc[0]
    top_mod = ranked_mod.sort_values("rank").iloc[0]
    top_mod_baseline_row = ranked_base[ranked_base["seq_id"] == top_mod["seq_id"]].iloc[0]

    pk_merged = pk_base.merge(pk_mod, on="seq_id", suffixes=("_base", "_mod"))
    vd_fold = float((pk_merged["Vd_L_mod"] / pk_merged["Vd_L_base"]).mean())
    kdeg_fold = float((pk_merged["k_deg_h_mod"] / pk_merged["k_deg_h_base"]).mean())
    f_fold = float((pk_merged["bioavailability_F_mod"] / pk_merged["bioavailability_F_base"]).mean())
    ka_fold = float((pk_merged["ka_h_mod"] / pk_merged["ka_h_base"]).mean())
    half_life_fold = float(((math.log(2) / pk_merged["k_deg_h_mod"]) / (math.log(2) / pk_merged["k_deg_h_base"])).mean())

    bio_merged = bio_base.merge(bio_mod, on="seq_id", suffixes=("_base", "_mod"))
    stability_base = float(bio_merged["nuclease_stability_score_base"].mean())
    stability_mod = float(bio_merged["nuclease_stability_score_mod"].mean())

    text = f"""# 4.2 篩選流程與 4.3 PK/PD、ADMET 結果文字

## 可直接放入論文的結果段落

### 4.2 篩選流程

本研究先以蛋白質結構中的兩個候選結合區域進行序列生成，兩個 site 共產生 {raw_total:,} 條原始序列；經長度限制（{target_min}-{target_max} nt）後保留 {retained_total:,} 條，去重後得到 {deduped:,} 條 all-site candidate pool。後續取排名前 {top_count} 條進入 PBPK/ADMET 模擬，並以結合親和力、結構摺疊、專一性、末端保護與可開發性指標整合成最終候選報告。最終報告保留 {final_count} 條序列，長度介於 {length_min}-{length_max} nt，預測 Kd 介於 {kd_min:.2f}-{kd_max:.2f} nM，composite score 介於 {comp_min:.3f}-{comp_max:.3f}。

最終候選的 specificity distance 落在 {spec_min:.2f}-{spec_max:.2f}，顯示模型在候選序列間仍能維持一定程度的目標區分能力。然而，三條候選在未修飾條件下皆被標記為 renal risk = {renal_risks}，且 MD 狀態為 {md_statuses}；因此本研究將 {pk_suggestions} 納入後續 PK/ADMET 改質策略，作為降低快速腎清除與提高體內穩定性的必要步驟。

### 4.3 PK/PD 與 ADMET 結果

PBPK 模擬比較未修飾序列與 peg/ps/ome/galnac 改質後的差異。改質後的平均 composite score 為未修飾條件的 {score_fold_mean:.2f} 倍；未修飾組最佳候選為 {top_base['seq_id']}（score = {top_base['composite_score']:.3f}），改質組最佳候選為 {top_mod['seq_id']}（score = {top_mod['composite_score']:.3f}），而 {top_mod['seq_id']} 在未修飾條件下的 score 為 {top_mod_baseline_row['composite_score']:.3f}。此結果表示化學改質會改變候選序列的相對優先順序，而非只等比例提高所有序列的排序分數。

PK 參數方面，改質後平均分布體積約為 baseline 的 {vd_fold:.2f} 倍，降解速率 kdeg 降至 baseline 的 {kdeg_fold:.3f} 倍，對應的估計半衰期約增加 {half_life_fold:.2f} 倍；bioavailability 提高為 {f_fold:.2f} 倍，而 ka 降至 {ka_fold:.2f} 倍。序列層級的 nuclease stability score 由平均 {stability_base:.3f} 提升至 {stability_mod:.3f}，支持 peg/ps/ome/galnac 改質主要透過降低降解速率與腎排除負荷來改善系統性暴露。

組織暴露方面，改質後 tumor AUC 平均提高 {tumor_fold_mean:.2f} 倍，kidney AUC 平均提高 {kidney_fold_mean:.2f} 倍，liver AUC 平均提高 {liver_fold_mean:.2f} 倍；相對地，bladder amount AUC 平均降至 baseline 的 {bladder_fold_mean:.3f} 倍。tumor/kidney AUC ratio 由 {tumor_kidney_base:.3f} 提升至 {tumor_kidney_mod:.3f}，代表目標組織暴露與腎臟暴露之間的相對比例有小幅改善。不過，kidney 與 liver AUC 仍隨整體暴露同步上升，因此改質結果應解讀為提高穩定性與全身暴露的模擬證據，而非已完全解決腎臟分布問題。

本節的 tumor 與 pancreas compartment 在來源檔中被標記為 inferred/surrogate extension，因此應作為相對排序與假設生成使用；正式論文中可明確寫成「PBPK-based in silico prioritization」，避免將其表述為實驗性藥效驗證。

## 圖說

**圖 4.2-1. Computational screening workflow.** 由蛋白質結合位點出發，經序列生成、長度篩選、all-site 去重、Top {top_count} PBPK/ADMET 模擬與最終多指標候選篩選，整理本研究的候選序列縮減流程。

**圖 4.2-2. Final candidate profiles.** 上半部顯示最終三條候選的 composite score，下半部以 heatmap 呈現 affinity、folding、specificity 與 end protection 四項正規化分數。三條候選的預測 Kd 皆落在低 nM 等級，但未修飾條件下仍有 high renal risk 與 MD wash-away 註記。

**圖 4.3-1. Modification-induced PK parameter shifts.** 每個點代表一條 aptamer，縱軸為 log2(modified/baseline)。改質後 Vd 與 bioavailability 上升，kdeg 與 ka 下降，符合穩定性提升與吸收/清除動態改變的模型預期。

**圖 4.3-2. ADMET composite ranking and organ AUC.** 左圖比較十條候選在未修飾與改質後的 ADMET composite score；右圖列出改質組排名前五名候選在 tumor、kidney 與 liver 的 AUC。改質提升 target exposure，但 kidney/liver 暴露亦同步增加。

**圖 4.3-3. Organ-level AUC fold-change after modification.** Heatmap 顯示各器官 AUC 的 log2 fold-change。大多數組織暴露上升，而 bladder burden 明顯下降，顯示改質主要影響腎排除與全身保留時間。

**圖 4.3-4. Target exposure versus kidney exposure.** 箭頭連接同一條 aptamer 在 baseline 與 modified 條件下的位置。改質後候選普遍往較高 tumor AUC 與較高 kidney AUC 移動，tumor/kidney 比值略有改善但仍需後續實驗確認。

## 產出檔案

- `figures/res_fig_4_2_screening_funnel.png`
- `figures/res_fig_4_2_final_candidate_profiles.png`
- `figures/res_fig_4_3_pk_parameter_shift.png`
- `figures/res_fig_4_3_admet_ranking.png`
- `figures/res_fig_4_3_organ_auc_fold_change.png`
- `figures/res_fig_4_3_tumor_kidney_exposure.png`
- `tables/final_candidate_summary.csv`
- `tables/pk_admet_paired_summary.csv`
"""
    (OUT_DIR / "results_text.md").write_text(text, encoding="utf-8")

    latex = r"""\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.90\linewidth]{09_publication/thesis_assets/section_4_2_screening_pk_admet/figures/res_fig_4_2_screening_funnel.png}
  \caption{Computational screening workflow.}
\end{figure}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.92\linewidth]{09_publication/thesis_assets/section_4_2_screening_pk_admet/figures/res_fig_4_2_final_candidate_profiles.png}
  \caption{Final candidate profiles across composite and normalized screening criteria.}
\end{figure}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.88\linewidth]{09_publication/thesis_assets/section_4_2_screening_pk_admet/figures/res_fig_4_3_pk_parameter_shift.png}
  \caption{Modification-induced PK parameter shifts.}
\end{figure}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=\linewidth]{09_publication/thesis_assets/section_4_2_screening_pk_admet/figures/res_fig_4_3_admet_ranking.png}
  \caption{ADMET composite ranking and top modified-candidate organ AUC.}
\end{figure}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=\linewidth]{09_publication/thesis_assets/section_4_2_screening_pk_admet/figures/res_fig_4_3_organ_auc_fold_change.png}
  \caption{Organ-level AUC fold-change after modification.}
\end{figure}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.82\linewidth]{09_publication/thesis_assets/section_4_2_screening_pk_admet/figures/res_fig_4_3_tumor_kidney_exposure.png}
  \caption{Target exposure versus kidney exposure in baseline and modified simulations.}
\end{figure}
"""
    (LATEX_DIR / "section_4_2_4_3_insert.tex").write_text(latex, encoding="utf-8")


def write_readme() -> None:
    readme = """# Section 4.2 Screening and 4.3 PK/PD-ADMET Assets

Generated from existing project outputs under `06_inference/outputs/final_screening_results`,
`06_inference/outputs/ui_design/ALL_SITES`, and `06_inference/outputs/ui_admet`.

## Rebuild

```powershell
python scripts\\validation\\build_thesis_4_2_screening_pk_admet_assets.py
```

The PBPK tumor and pancreas compartments are model extensions in the source
provenance. Use these figures for in silico prioritization language, not as
experimental efficacy claims.
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    configure_matplotlib()

    summary = load_json(ALL_SITE_SUMMARY)
    final_df = read_csv(FINAL_REPORT)
    top_candidates = read_csv(TOP_ALL_SITES)

    ranked_base = read_csv(ADMET_BASE / "ranked_candidates.csv")
    ranked_mod = read_csv(ADMET_MOD / "ranked_candidates.csv")
    pk_base = read_csv(ADMET_BASE / "pk_parameters.csv")
    pk_mod = read_csv(ADMET_MOD / "pk_parameters.csv")
    bio_base = read_csv(ADMET_BASE / "biophysical_features.csv")
    bio_mod = read_csv(ADMET_MOD / "biophysical_features.csv")
    matrix_base = read_csv(ADMET_BASE / "organ_auc_confusion_matrix.csv")
    matrix_mod = read_csv(ADMET_MOD / "organ_auc_confusion_matrix.csv")

    top_count = len(top_candidates)
    final_count = len(final_df)

    final_summary, admet_summary = build_summary_tables(final_df, ranked_base, ranked_mod, pk_base, pk_mod, bio_base, bio_mod)

    plot_screening_funnel(summary, top_count=top_count, final_count=final_count)
    plot_final_candidate_profiles(final_df)
    plot_pk_parameter_shift(pk_base, pk_mod)
    plot_admet_ranking(ranked_base, ranked_mod)
    plot_organ_fold_change_heatmap(matrix_base, matrix_mod, ranked_base, ranked_mod)
    plot_tumor_kidney_scatter(ranked_base, ranked_mod)

    write_results_text(summary, top_count, final_summary, admet_summary, ranked_base, ranked_mod, pk_base, pk_mod, bio_base, bio_mod)
    write_readme()
    print(f"Wrote assets to {OUT_DIR}")


if __name__ == "__main__":
    main()
