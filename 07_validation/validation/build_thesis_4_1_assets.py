from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "09_publication/thesis_assets" / "section_4_1_generation_model"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
LATEX_DIR = OUT_DIR / "latex"


RUNS: list[dict[str, Any]] = [
    {
        "key": "lm_pretraining",
        "stage": "DNA/aptamer LM pretraining",
        "short_stage": "Generator LM Pretrain",
        "stage_zh": "序列語言模型預訓練",
        "checkpoint": ROOT / "05_model_output/checkpoints" / "generator_lm_official_v3",
        "figure": "res_fig_4_1a_lm_pretraining.png",
        "loss_keys": ["train_loss", "val_loss"],
        "quality_keys": ["train_perplexity", "val_perplexity"],
        "primary_metrics": ["perplexity", "seq_validity", "seq_unique_frac"],
        "caption_zh": (
            "DNA/aptamer language model pretraining 之訓練曲線。"
            "左圖比較 training 與 validation loss，右圖比較 perplexity，"
            "用於確認序列先驗模型是否穩定收斂。"
        ),
        "label": "fig:gen_lm_pretraining_curve",
    },
    {
        "key": "conditional_generator",
        "stage": "Protein-conditioned generator",
        "short_stage": "Conditional Generator",
        "stage_zh": "蛋白條件式生成器微調",
        "checkpoint": ROOT / "05_model_output/checkpoints" / "generator_conditional_official_v3",
        "figure": "res_fig_4_1b_conditional_generator.png",
        "loss_keys": ["train_loss", "val_loss"],
        "quality_keys": ["train_perplexity", "val_perplexity", "scorer_compat_mean"],
        "primary_metrics": [
            "perplexity",
            "scorer_compat_mean",
            "scorer_specificity_mean",
            "seq_validity",
        ],
        "caption_zh": (
            "蛋白條件式 generator 微調之訓練曲線。"
            "validation loss/perplexity 反映條件生成誤差，scorer compatibility mean "
            "則作為生成序列與指定蛋白位點相容性的訓練期代理指標。"
        ),
        "label": "fig:gen_conditional_training_curve",
    },
    {
        "key": "diffusion_generator",
        "stage": "Diffusion generator",
        "short_stage": "Diffusion Generator",
        "stage_zh": "Diffusion 生成器訓練",
        "checkpoint": ROOT / "05_model_output/checkpoints" / "generator_diffusion_official_v1",
        "figure": "res_fig_4_1c_diffusion_generator.png",
        "loss_keys": ["train_loss", "val_loss"],
        "quality_keys": ["train_token_acc", "val_token_acc", "val_corrupt_frac"],
        "primary_metrics": ["token_acc", "scorer_compat_mean", "seq_validity"],
        "caption_zh": (
            "Diffusion generator 訓練曲線。"
            "左圖呈現 denoising loss 的收斂情形，右圖呈現 token-level accuracy "
            "與 validation corruption fraction，以檢查模型是否能復原受擾動的 aptamer token。"
        ),
        "label": "fig:gen_diffusion_training_curve",
    },
    {
        "key": "dpo_generator",
        "stage": "DPO preference refinement",
        "short_stage": "DPO",
        "stage_zh": "DPO 偏好式微調",
        "checkpoint": ROOT / "05_model_output/checkpoints" / "generator_dpo_official_v4",
        "figure": "res_fig_4_1d_dpo_refinement.png",
        "loss_keys": ["train_loss", "val_loss"],
        "quality_keys": ["kl_div"],
        "primary_metrics": ["loss", "seq_validity"],
        "caption_zh": (
            "DPO preference refinement 訓練曲線。"
            "loss 與 KL divergence 用於監控偏好式最佳化是否在維持原始序列分布的同時，"
            "朝 scorer 所偏好的候選方向調整。"
        ),
        "label": "fig:gen_dpo_training_curve",
    },
    {
        "key": "scorer_finetune",
        "stage": "Scorer finetuning",
        "short_stage": "Scorer Finetune",
        "stage_zh": "Scorer/判別器微調",
        "checkpoint": ROOT / "05_model_output/checkpoints" / "finetune_all_official_v6",
        "figure": "res_fig_4_1e_scorer_finetune.png",
        "loss_keys": ["train_loss", "val_loss"],
        "quality_keys": ["train_pair_acc", "val_pair_acc", "val_kd_r"],
        "primary_metrics": ["pair_acc", "kd_r", "kd_mae"],
        "caption_zh": (
            "Scorer 微調之訓練曲線。"
            "pair accuracy 檢查 protein site--aptamer pair 判別能力，"
            "$K_D$ correlation 則反映相對親和力代理分數的排序一致性。"
        ),
        "label": "fig:scorer_finetune_training_curve",
    },
]


LABELS = {
    "train_loss": "train loss",
    "val_loss": "validation loss",
    "train_perplexity": "train perplexity",
    "val_perplexity": "validation perplexity",
    "scorer_compat_mean": "scorer compatibility mean",
    "train_token_acc": "train token accuracy",
    "val_token_acc": "validation token accuracy",
    "val_corrupt_frac": "validation corrupt fraction",
    "kl_div": "KL divergence",
    "seq_validity": "sequence validity",
    "train_pair_acc": "train pair accuracy",
    "val_pair_acc": "validation pair accuracy",
    "val_kd_r": "validation Kd r",
}


METRIC_LABELS = {
    "perplexity": "PPL",
    "seq_validity": "validity",
    "seq_unique_frac": "unique frac.",
    "scorer_compat_mean": "compatibility",
    "scorer_specificity_mean": "specificity",
    "token_acc": "token acc.",
    "loss": "loss",
    "kl_div": "KL",
    "pair_acc": "pair acc.",
    "kd_r": "Kd r",
    "kd_mae": "Kd MAE",
}


def parse_value(value: str) -> float | str | None:
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return value


def load_history(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "history.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [{k: parse_value(v) for k, v in row.items()} for row in csv.DictReader(f)]


def load_best_metrics(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "best_metrics.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def numeric(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, (int, float)):
        if abs(value) >= 100:
            return f"{value:.1f}"
        if abs(value) >= 10:
            return f"{value:.3f}"
        return f"{value:.{digits}f}"
    return str(value)


def tex_escape(value: Any) -> str:
    text = str(value)
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
    )


def best_epoch(history: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in history if numeric(row, "val_loss") is not None]
    if not rows:
        return history[-1]
    return min(rows, key=lambda row: numeric(row, "val_loss") or float("inf"))


def metric_summary(run: dict[str, Any], best_metrics: dict[str, Any]) -> str:
    parts = []
    for key in run["primary_metrics"]:
        if key in best_metrics:
            parts.append(f"{METRIC_LABELS.get(key, key)}={fmt(best_metrics[key])}")
    return ", ".join(parts) if parts else "-"


def setup_dirs() -> None:
    for path in [FIG_DIR, TABLE_DIR, LATEX_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def plot_keys(ax: Any, history: list[dict[str, Any]], keys: list[str], title: str) -> None:
    xs = [numeric(row, "epoch") for row in history]
    plotted = False
    for key in keys:
        pairs = [
            (x, numeric(row, key))
            for x, row in zip(xs, history)
            if x is not None and numeric(row, key) is not None
        ]
        if not pairs:
            continue
        ax.plot(
            [x for x, _ in pairs],
            [y for _, y in pairs],
            linewidth=1.8,
            label=LABELS.get(key, key),
        )
        plotted = True
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.grid(True, alpha=0.25)
    if plotted:
        ax.legend(fontsize=8)


def make_individual_plots(histories: dict[str, list[dict[str, Any]]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    for run in RUNS:
        history = histories[run["key"]]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
        fig.suptitle(run["short_stage"], fontsize=12, fontweight="bold")
        plot_keys(axes[0], history, run["loss_keys"], "Loss")
        plot_keys(axes[1], history, run["quality_keys"], "Metrics")
        fig.savefig(FIG_DIR / run["figure"], dpi=220)
        plt.close(fig)


def make_overview_plot(histories: dict[str, list[dict[str, Any]]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(len(RUNS), 2, figsize=(11, 14), constrained_layout=True)
    for row_idx, run in enumerate(RUNS):
        history = histories[run["key"]]
        axes[row_idx][0].set_ylabel(run["short_stage"], fontsize=8)
        plot_keys(axes[row_idx][0], history, run["loss_keys"], "Loss")
        plot_keys(axes[row_idx][1], history, run["quality_keys"], "Metrics")
    fig.suptitle("Training Overview", fontsize=14, fontweight="bold")
    fig.savefig(FIG_DIR / "res_fig_4_1_training_overview.png", dpi=220)
    plt.close(fig)


def build_summary_rows(
    histories: dict[str, list[dict[str, Any]]],
    best_metrics_by_run: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for run in RUNS:
        history = histories[run["key"]]
        best = best_epoch(history)
        final = history[-1]
        best_metrics = best_metrics_by_run[run["key"]]
        rows.append(
            {
                "stage": run["stage"],
                "stage_zh": run["stage_zh"],
                "checkpoint": str(run["checkpoint"].relative_to(ROOT)),
                "epochs": int(numeric(final, "epoch") or len(history)),
                "best_epoch": int(numeric(best, "epoch") or 0),
                "best_val_loss": numeric(best, "val_loss"),
                "final_train_loss": numeric(final, "train_loss"),
                "final_val_loss": numeric(final, "val_loss"),
                "primary_metrics": metric_summary(run, best_metrics),
            }
        )
    return rows


def write_summary_csv(rows: list[dict[str, Any]]) -> None:
    path = TABLE_DIR / "training_summary.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_summary_tex(rows: list[dict[str, Any]]) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{生成模型與 scorer 訓練結果摘要。Best epoch 依 validation loss 最小值選取；主要品質指標則直接讀取各 checkpoint 的 \texttt{best\_metrics.json}。}",
        r"\label{tab:generation_training_summary}",
        r"\small",
        r"\begin{tabular}{p{0.24\linewidth}rrrrp{0.27\linewidth}}",
        r"\hline",
        r"訓練階段 & Epochs & Best epoch & Best val. loss & Final val. loss & 主要品質指標 \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    tex_escape(row["stage_zh"]),
                    str(row["epochs"]),
                    str(row["best_epoch"]),
                    fmt(row["best_val_loss"]),
                    fmt(row["final_val_loss"]),
                    tex_escape(row["primary_metrics"]),
                ]
            )
            + r" \\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])
    (TABLE_DIR / "training_summary_table.tex").write_text("\n".join(lines), encoding="utf-8")


def write_latex_insert(rows: list[dict[str, Any]]) -> None:
    rel_table = (TABLE_DIR / "training_summary_table.tex").relative_to(ROOT).as_posix()
    lines = [
        "% Generated by 07_validation/validation/build_thesis_4_1_assets.py",
        "% Place this block near \\subsection{生成模型表現}.",
        "",
        "本研究之生成模型訓練結果整理自各階段 checkpoint 所保存之 history log 與 best metrics。"
        "表 \\ref{tab:generation_training_summary} 摘要各模型階段的 validation loss 與主要品質指標；"
        "圖 \\ref{fig:gen_training_overview} 則彙整 loss、perplexity、token accuracy、compatibility score "
        "與 pair accuracy 等訓練監控曲線。由於不同訓練階段的任務定義不同，"
        "本節不將所有品質指標統稱為 accuracy，而是依模型任務分別解讀。",
        "",
        rf"\input{{\detokenize{{{rel_table}}}}}",
        "",
        r"\begin{figure}[htbp]",
        r"  \centering",
        r"  \includegraphics[width=0.98\linewidth]{\detokenize{09_publication/thesis_assets/section_4_1_generation_model/figures/res_fig_4_1_training_overview.png}}",
        r"  \caption{生成模型與 scorer 各訓練階段之監控曲線總覽。左欄呈現 optimization loss，右欄依訓練任務呈現 perplexity、token accuracy、scorer compatibility、KL divergence 或 pair accuracy 等品質指標。}",
        r"  \label{fig:gen_training_overview}",
        r"\end{figure}",
        "",
    ]
    for run in RUNS:
        rel_fig = (FIG_DIR / run["figure"]).relative_to(ROOT).as_posix()
        lines.extend(
            [
                r"\begin{figure}[htbp]",
                r"  \centering",
                rf"  \includegraphics[width=0.92\linewidth]{{\detokenize{{{rel_fig}}}}}",
                rf"  \caption{{{run['caption_zh']}}}",
                rf"  \label{{{run['label']}}}",
                r"\end{figure}",
                "",
            ]
        )
    (LATEX_DIR / "section_4_1_insert.tex").write_text("\n".join(lines), encoding="utf-8")


def write_readme(rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Section 4.1 Generation Model Assets",
        "",
        "Generated from tracked training artifacts in `05_model_output/checkpoints/`.",
        "The numbers are read from `history.csv` and `best_metrics.json`; no synthetic metrics are inserted.",
        "",
        "## Files",
        "",
        "- `figures/res_fig_4_1_training_overview.png`: combined overview for Section 4.1.",
        "- `figures/res_fig_4_1a_lm_pretraining.png`: LM pretraining curves.",
        "- `figures/res_fig_4_1b_conditional_generator.png`: conditional generator curves.",
        "- `figures/res_fig_4_1c_diffusion_generator.png`: diffusion generator curves.",
        "- `figures/res_fig_4_1d_dpo_refinement.png`: DPO refinement curves.",
        "- `figures/res_fig_4_1e_scorer_finetune.png`: scorer finetuning curves.",
        "- `tables/training_summary.csv`: machine-readable summary.",
        "- `tables/training_summary_table.tex`: LaTeX table only.",
        "- `latex/section_4_1_insert.tex`: ready-to-paste LaTeX block.",
        "",
        "## Sources",
        "",
    ]
    for row in rows:
        lines.append(
            f"- {row['stage']}: `{row['checkpoint']}` "
            f"(epochs={row['epochs']}, best_epoch={row['best_epoch']}, "
            f"best_val_loss={fmt(row['best_val_loss'])})"
        )
    lines.extend(
        [
            "",
            "## Rebuild",
            "",
            "```powershell",
            "python scripts\\validation\\build_thesis_4_1_assets.py",
            "```",
            "",
            "Interpretation note: LM and conditional generator stages are better discussed with loss/perplexity and scorer compatibility, "
            "diffusion uses token accuracy, and scorer finetuning uses pair accuracy plus Kd correlation.",
            "",
        ]
    )
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    setup_dirs()
    histories = {run["key"]: load_history(run["checkpoint"]) for run in RUNS}
    best_metrics_by_run = {run["key"]: load_best_metrics(run["checkpoint"]) for run in RUNS}
    rows = build_summary_rows(histories, best_metrics_by_run)
    make_individual_plots(histories)
    make_overview_plot(histories)
    write_summary_csv(rows)
    write_summary_tex(rows)
    write_latex_insert(rows)
    write_readme(rows)
    print(f"[OK] Wrote Section 4.1 assets to {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
