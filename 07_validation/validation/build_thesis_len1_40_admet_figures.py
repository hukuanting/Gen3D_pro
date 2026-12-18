from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ADMET_DIR = ROOT / "07_validation/admet"
if str(ADMET_DIR) not in sys.path:
    sys.path.insert(0, str(ADMET_DIR))

from aptamerpk import InputParser, _simulate_worker, load_config  # noqa: E402
from compartments import CONFUSION_MATRIX_ORGANS, REPORT_ORGAN_ORDER  # noqa: E402


RUN_DIR = ROOT / "06_inference/outputs" / "thesis_len1_40_workflow"
DESIGN_TOP = RUN_DIR / "design" / "ALL_SITES" / "top_candidates_all_sites.csv"
BASE_INPUT = RUN_DIR / "admet_inputs" / "baseline_input.csv"
MOD_INPUT = RUN_DIR / "admet_inputs" / "modified_input.csv"
BASE_OUT = RUN_DIR / "07_validation/admet" / "baseline"
MOD_OUT = RUN_DIR / "07_validation/admet" / "modified"
BLAST_SUMMARY = RUN_DIR / "toxicity" / "human_blast_summary.csv"

ASSET_DIR = ROOT / "09_publication/thesis_assets" / "section_4_2_len1_40_admet"
FIG_DIR = ASSET_DIR / "figures"
TABLE_DIR = ASSET_DIR / "tables"


ORGAN_COLORS = {
    "aorta": "#4c78a8",
    "venous": "#9ecae9",
    "heart": "#c44e52",
    "lung": "#64a66d",
    "liver": "#f28e2b",
    "kidney": "#1f77b4",
    "spleen": "#7b61a8",
    "stomach": "#8c8c8c",
    "pancreas": "#45b7b8",
    "bone": "#bab0ac",
    "muscle": "#59a14f",
    "tumor": "#d62728",
}

KEY_ORGANS = {"tumor", "kidney", "liver", "spleen", "lung"}
CURVE_ORGANS = [
    organ
    for organ in REPORT_ORGAN_ORDER
    if organ not in {"aorta", "venous", "bladder", "gallbladder"}
]


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def configure_matplotlib() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "figure.titlesize": 12,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_fig(fig: Any, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")


def simulate_input(input_path: Path) -> dict[str, dict[str, Any]]:
    cfg = load_config()
    cfg["t_max_h"] = 1.0
    cfg["n_timepoints"] = 1200
    cfg["dose_mg"] = 10.0
    cfg["target_organ"] = "tumor"
    records = InputParser().parse(str(input_path))
    out: dict[str, dict[str, Any]] = {}
    for record in records:
        item = _simulate_worker((record, cfg))
        if item is None:
            continue
        out[str(item["seq_id"])] = item
    return out


def load_toxicity(top: pd.DataFrame) -> pd.DataFrame:
    seq_rows = []
    for i, row in top.head(10).reset_index(drop=True).iterrows():
        seq = str(row["sequence"]).upper()
        seq_rows.append(
            {
                "seq_id": f"APT_{i:02d}",
                "sequence": seq,
                "length": len(seq),
                "cpg_count": seq.count("CG"),
                "has_cpg": seq.count("CG") > 0,
                "max_homopolymer_run": int(row.get("max_homopolymer_run", 0)),
                "developability_penalty": float(row.get("developability_penalty", 0.0)),
            }
        )
    tox = pd.DataFrame(seq_rows)

    if BLAST_SUMMARY.exists():
        blast = pd.read_csv(BLAST_SUMMARY)
        blast["blast_identity_pct"] = pd.to_numeric(blast["identity_pct"], errors="coerce").fillna(0.0)
        blast["blast_query_coverage"] = pd.to_numeric(blast["query_coverage"], errors="coerce").fillna(0.0)
        blast["blast_align_length"] = pd.to_numeric(blast["align_length"], errors="coerce").fillna(0).astype(int)
        blast["human_blast_hit"] = (blast["blast_align_length"] >= 16) & (blast["blast_identity_pct"] >= 0.90)
        blast_cols = [
            "seq_id",
            "hit_id",
            "hit_def",
            "evalue",
            "blast_identity_pct",
            "blast_query_coverage",
            "blast_align_length",
            "human_blast_hit",
        ]
        tox = tox.merge(blast[blast_cols], on="seq_id", how="left")
    else:
        tox["hit_id"] = ""
        tox["hit_def"] = "BLAST_NOT_RUN"
        tox["evalue"] = np.nan
        tox["blast_identity_pct"] = 0.0
        tox["blast_query_coverage"] = 0.0
        tox["blast_align_length"] = 0
        tox["human_blast_hit"] = False

    tox["human_blast_hit"] = tox["human_blast_hit"].fillna(False).astype(bool)
    tox["toxicity_flag"] = tox["has_cpg"] | tox["human_blast_hit"]
    tox["toxicity_label"] = tox.apply(tox_label, axis=1)
    tox.to_csv(TABLE_DIR / "toxicity_flags.csv", index=False, encoding="utf-8-sig")
    return tox


def tox_label(row: pd.Series) -> str:
    parts: list[str] = []
    if bool(row.get("has_cpg", False)):
        parts.append(f"CpG={int(row.get('cpg_count', 0))}")
    if bool(row.get("human_blast_hit", False)):
        pct = 100.0 * float(row.get("blast_identity_pct", 0.0))
        cov = 100.0 * float(row.get("blast_query_coverage", 0.0))
        aln = int(row.get("blast_align_length", 0))
        parts.append(f"BLAST {aln}nt/{pct:.0f}%/{cov:.0f}%cov")
    return "T: " + "; ".join(parts) if parts else "T: none"


def build_rank_table(tox: pd.DataFrame) -> pd.DataFrame:
    base = pd.read_csv(BASE_OUT / "ranked_candidates.csv")
    mod = pd.read_csv(MOD_OUT / "ranked_candidates.csv")
    merged = base.merge(mod, on="seq_id", suffixes=("_baseline", "_modified"))
    merged = merged.merge(tox, on="seq_id", how="left")
    merged["score_fold_change"] = merged["composite_score_modified"] / merged["composite_score_baseline"]
    merged["tumor_auc_fold_change"] = merged["tumor_auc_suv_h_modified"] / merged["tumor_auc_suv_h_baseline"]
    merged["kidney_auc_fold_change"] = merged["kidney_auc_suv_h_modified"] / merged["kidney_auc_suv_h_baseline"]
    merged = merged.sort_values("rank_modified").reset_index(drop=True)
    merged.to_csv(TABLE_DIR / "admet_ranked_before_after_with_toxicity.csv", index=False, encoding="utf-8-sig")
    return merged


def plot_time_curves(
    seq_id: str,
    base_sim: dict[str, dict[str, Any]],
    mod_sim: dict[str, dict[str, Any]],
    rank_table: pd.DataFrame,
    tox: pd.DataFrame,
) -> None:
    import matplotlib.pyplot as plt

    row = rank_table[rank_table["seq_id"] == seq_id].iloc[0]
    tox_row = tox[tox["seq_id"] == seq_id].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), sharey=True, constrained_layout=False)
    scenarios = [("Unmodified", base_sim[seq_id]), ("Modified", mod_sim[seq_id])]

    max_y = 0.0
    for _, item in scenarios:
        curves = item["suv_like"]
        for organ in CURVE_ORGANS:
            if organ in curves:
                vals = np.asarray(curves[organ], dtype=float)
                finite = vals[np.isfinite(vals)]
                if finite.size:
                    max_y = max(max_y, float(np.max(finite)))

    for ax, (title, item) in zip(axes, scenarios):
        curves = item["suv_like"]
        time_min = np.asarray(curves["time"], dtype=float) * 60.0
        for organ in CURVE_ORGANS:
            curve = curves.get(organ)
            if curve is None:
                continue
            lw = 2.4 if organ in KEY_ORGANS else 1.15
            alpha = 0.98 if organ in KEY_ORGANS else 0.52
            zorder = 3 if organ in KEY_ORGANS else 2
            ax.plot(
                time_min,
                curve,
                label=organ,
                color=ORGAN_COLORS.get(organ, "#4d4d4d"),
                lw=lw,
                alpha=alpha,
                zorder=zorder,
        )
        ax.set_title(title, loc="left", weight="bold", pad=8)
        ax.grid(alpha=0.16, linewidth=0.8)
        ax.set_xlim(0, 60)
        if max_y > 0:
            ax.set_ylim(0, max_y * 1.18)
        badge_color = "#b3261e" if bool(tox_row["toxicity_flag"]) else "#6b7280"
        ax.text(
            0.965,
            0.935,
            "T" if bool(tox_row["toxicity_flag"]) else "T-",
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="white",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor=badge_color,
                edgecolor=badge_color,
                linewidth=0.0,
            ),
        )
    axes[0].set_ylabel("SUV-like concentration (a.u.)")
    handles, labels = axes[1].get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: (labels[i] not in KEY_ORGANS, labels[i]))
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="lower center",
        ncol=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
        handlelength=2.0,
        columnspacing=1.2,
    )
    fig.text(0.5, 0.115, "Time (min)", ha="center", va="center", fontsize=10)
    fig.suptitle(
        f"{seq_id}: organ concentration-time profile",
        x=0.02,
        ha="left",
        weight="bold",
    )
    fig.subplots_adjust(left=0.07, right=0.995, top=0.82, bottom=0.22, wspace=0.045)
    save_fig(fig, "fig_1_organ_time_curves_before_after")
    plt.close(fig)


def matrix_pivot(path: Path, order: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    pivot = df.pivot(index="seq_id", columns="organ", values="auc_value")
    columns = [c for c in CONFUSION_MATRIX_ORGANS if c in pivot.columns]
    return pivot.reindex(index=order, columns=columns).fillna(0.0)


def format_value(value: float) -> str:
    if value >= 10:
        return f"{value:.1f}"
    if value >= 1:
        return f"{value:.2f}"
    if value >= 0.01:
        return f"{value:.3f}"
    return f"{value:.1e}"


def plot_confusion_matrices(rank_table: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    order = rank_table["seq_id"].tolist()
    base = matrix_pivot(BASE_OUT / "organ_auc_confusion_matrix.csv", order)
    mod = matrix_pivot(MOD_OUT / "organ_auc_confusion_matrix.csv", order)
    all_display = np.log1p(np.concatenate([base.to_numpy().reshape(-1), mod.to_numpy().reshape(-1)]))
    all_display = all_display[np.isfinite(all_display)]
    norm = Normalize(vmin=float(np.percentile(all_display, 2)), vmax=float(np.percentile(all_display, 98)), clip=True)
    cmap = plt.get_cmap("magma")

    fig = plt.figure(figsize=(13.8, 6.15), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.72, 5.6, 5.6])
    ax_t = fig.add_subplot(gs[0, 0])
    axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]

    tox_values = rank_table["toxicity_flag"].astype(bool).to_numpy()
    tox_matrix = tox_values.reshape(-1, 1).astype(float)
    ax_t.imshow(tox_matrix, cmap=plt.get_cmap("Reds"), vmin=0, vmax=1, aspect="auto")
    ax_t.set_xticks([0], ["T"])
    ylabels = [str(r.seq_id) for r in rank_table.itertuples()]
    ax_t.set_yticks(np.arange(len(order)), ylabels)
    ax_t.tick_params(axis="y", labelsize=8.0, length=0)
    ax_t.tick_params(axis="x", length=0)
    ax_t.set_title("Toxicity", weight="bold", pad=8)
    for i, flag in enumerate(tox_values):
        ax_t.text(0, i, "T" if flag else "-", ha="center", va="center", color="white" if flag else "#555555", weight="bold")
    for spine in ax_t.spines.values():
        spine.set_visible(False)

    for ax, title, pivot in zip(axes, ["Unmodified", "Modified"], [base, mod]):
        raw = pivot.to_numpy(dtype=float)
        display = np.log1p(raw)
        im = ax.imshow(display, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(title, loc="left", weight="bold", pad=8)
        ax.set_xticks(np.arange(len(pivot.columns)), [c.replace("_", " ") for c in pivot.columns], rotation=35, ha="right")
        ax.set_yticks(np.arange(len(order)), [""] * len(order))
        ax.tick_params(axis="y", length=0)
        ax.set_xticks(np.arange(-0.5, len(pivot.columns), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.5, alpha=0.35)
        ax.tick_params(which="minor", bottom=False, left=False)

    cbar = fig.colorbar(im, ax=axes, shrink=0.86, pad=0.012)
    cbar.set_label("log1p(AUC)")
    fig.suptitle(
        "Organ residual exposure matrix",
        x=0.02,
        ha="left",
        weight="bold",
    )
    save_fig(fig, "fig_2_organ_auc_confusion_matrix_before_after_toxicity")
    plt.close(fig)


def write_text(rank_table: pd.DataFrame, selected_seq: str) -> None:
    top = rank_table.iloc[0]
    toxic_count = int(rank_table["toxicity_flag"].sum())
    cpg_count = int(rank_table["has_cpg"].sum())
    blast_count = int(rank_table["human_blast_hit"].sum())
    score_fold = float(rank_table["score_fold_change"].mean())
    tumor_fold = float(rank_table["tumor_auc_fold_change"].mean())
    kidney_fold = float(rank_table["kidney_auc_fold_change"].mean())
    liver_fold = float((rank_table["liver_auc_suv_h_modified"] / rank_table["liver_auc_suv_h_baseline"]).mean())
    bladder_fold = float((rank_table["bladder_amount_auc_h_modified"] / rank_table["bladder_amount_auc_h_baseline"]).mean())

    top_tumor_base = float(top.tumor_auc_suv_h_baseline)
    top_tumor_mod = float(top.tumor_auc_suv_h_modified)
    top_kidney_mod = float(top.kidney_auc_suv_h_modified)
    top_liver_mod = float(top.liver_auc_suv_h_modified)

    text = f"""# PK/PD 與 ADMET 結果

本研究以 HD1--thrombin 複合物與 thrombin apo 結構為輸入，將 aptamer 生成長度設定為 1-40 nt，並以 all-site 設計流程取得 750 條去重候選序列。後續取生成模型排序前 10 條序列進入 PBPK/ADMET 模擬，分別比較未修飾條件與 PEG、PS、2'-OMe、GalNAc 組合修飾後的器官暴露變化。此設計可直接評估化學修飾是否改善候選序列在體內的保留時間，同時觀察其對腎臟、肝臟與其他非目標器官累積的影響。

整體而言，化學修飾後 Top 10 候選的 ADMET composite score 平均提升 {score_fold:.2f} 倍，tumor AUC 平均提升 {tumor_fold:.2f} 倍，kidney AUC 平均提升 {kidney_fold:.2f} 倍，liver AUC 平均提升 {liver_fold:.2f} 倍；相對地，bladder amount AUC 降至未修飾條件的 {bladder_fold:.3f} 倍。這表示 PEG 與核酸穩定化修飾能降低快速排除並提高系統性暴露，但其效果並非只侷限於目標組織，而是伴隨腎臟與肝臟暴露同步增加。因此，候選排序不能只依據 tumor exposure，而需同時考慮 kidney/liver burden 與毒性標記。

在改質條件下，排名最高的候選為 {top.seq_id}，其 composite score 由未修飾條件的 {top.composite_score_baseline:.3f} 提升至 {top.composite_score_modified:.3f}。此候選的 tumor AUC 由 {top_tumor_base:.3f} 增加至 {top_tumor_mod:.3f} SUV*h，顯示修飾後目標組織暴露明顯提高；然而其 modified kidney AUC 與 liver AUC 分別為 {top_kidney_mod:.3f} 與 {top_liver_mod:.3f} SUV*h，仍提示非目標器官累積不可忽略。濃度時間曲線亦顯示，修飾後多數器官曲線的早期峰值與後續殘留皆高於未修飾條件，符合修飾後降解與排除速率下降的模型預期。

為了將 ADMET 中的 toxicity 概念整合到候選選擇，本研究在圖中加入 T 標記。T 標記代表該序列含有 CpG motif 或出現 human BLAST short-hit warning。Top 10 候選中共有 {toxic_count}/10 條被標記為 T，其中 {cpg_count}/10 條含 CpG motif，{blast_count}/10 條具有短片段 human BLAST warning。由於本研究的 BLAST warning 多屬短序列比對，其意義應解讀為 early-stage off-target/toxicity alert，而非已確認的人體基因功能性結合。實務上，若某序列同時具有高 ADMET score 與 T 標記，應優先進行序列再設計或以修飾策略降低免疫刺激與潛在 off-target 風險。

綜合上述結果，化學修飾可明顯改善 aptamer 的體內暴露與保留，但也會放大非目標器官分布，因此本研究將 organ exposure matrix 與 T toxicity marker 一併呈現。此視覺化方式可使使用者快速比較不同候選在 tumor、kidney、liver 與其他器官的殘留差異，並在高暴露候選中排除具有明顯序列風險的分子。後續實驗驗證應優先針對高 tumor exposure、較低 kidney/liver burden、且無 T 標記或 T 風險可被修飾消除的候選進行。

## 圖說

圖 1. 化學修飾前後的器官濃度時間曲線。以改質後排名第一的 {selected_seq} 為例，比較未修飾與 PEG+PS+2'-OMe+GalNAc 修飾後 0-60 分鐘內各器官 SUV-like concentration。圖中 T 代表 CpG 或 human BLAST toxicity warning。

圖 2. 化學修飾前後的器官殘留矩陣。橫軸為器官，縱軸為 Top 10 aptamer，排序依 modified ADMET rank。顏色代表 log1p(AUC)，左側 T 欄標示序列毒性警訊。
"""
    (ASSET_DIR / "results_text.md").write_text(text, encoding="utf-8")
    (ASSET_DIR / "pkpd_admet_results_section.md").write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    configure_matplotlib()
    top = pd.read_csv(DESIGN_TOP).head(10)
    tox = load_toxicity(top)
    rank_table = build_rank_table(tox)
    base_sim = simulate_input(BASE_INPUT)
    mod_sim = simulate_input(MOD_INPUT)
    selected_seq = str(rank_table.iloc[0]["seq_id"])
    plot_time_curves(selected_seq, base_sim, mod_sim, rank_table, tox)
    plot_confusion_matrices(rank_table)
    write_text(rank_table, selected_seq)

    # Save compact simulation metadata for traceability.
    meta_rows = []
    for scenario, sims in [("baseline", base_sim), ("modified", mod_sim)]:
        for seq_id, item in sims.items():
            meta_rows.append(
                {
                    "scenario": scenario,
                    "seq_id": seq_id,
                    "pk": asdict(item["pk"]),
                    "features": asdict(item["features"]),
                }
            )
    pd.DataFrame(meta_rows).to_json(TABLE_DIR / "simulation_metadata.json", orient="records", indent=2)
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
