from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "09_publication/thesis_assets" / "section_4_1_generation_model" / "method_model_curves"


MODELS: list[dict[str, Any]] = [
    {
        "key": "scorer",
        "title": "Scorer Finetuning",
        "title_zh": "Scorer/判別器微調",
        "source": ROOT / "05_model_output/checkpoints" / "finetune_all_official_v6" / "history.csv",
        "method_ref": "方法學第 3.3 節：dual-tower scorer，並於訓練策略中描述 pretraining/finetuning。",
        "loss_file": "res_01_scorer_loss_curve.png",
        "metric_file": "res_02_scorer_accuracy_curve.png",
        "loss_keys": [("train_loss", "Training loss"), ("val_loss", "Validation loss")],
        "metric_keys": [("train_pair_acc", "Training pair accuracy"), ("val_pair_acc", "Validation pair accuracy")],
        "metric_name": "pair accuracy",
        "metric_kind": "accuracy",
        "loss_caption": "Scorer training and validation loss.",
        "metric_caption": "Scorer pair classification accuracy.",
        "text_zh": (
            "scorer 是本研究中判斷 protein site--aptamer pair 是否相容的判別模型。"
            "Loss 曲線用於觀察多任務判別學習是否收斂；pair accuracy 曲線則直接反映模型區分正配對與 hard negative/off-target 配對的能力。"
        ),
    },
    {
        "key": "generator_lm",
        "title": "Generator Phase 1: DNA/Aptamer LM Pretraining",
        "title_zh": "Generator 第一階段：DNA/aptamer 語言模型預訓練",
        "source": ROOT / "05_model_output/checkpoints" / "generator_lm_official_v3" / "history.csv",
        "method_ref": "方法學訓練策略：第一階段為無條件 DNA/aptamer language model pretraining。",
        "loss_file": "res_03_generator_lm_loss_curve.png",
        "metric_file": "res_04_generator_lm_perplexity_curve.png",
        "loss_keys": [("train_loss", "Training loss"), ("val_loss", "Validation loss")],
        "metric_keys": [("train_perplexity", "Training perplexity"), ("val_perplexity", "Validation perplexity")],
        "metric_name": "perplexity",
        "metric_kind": "generation_quality",
        "loss_caption": "Unconditional DNA/aptamer language model training and validation loss.",
        "metric_caption": "Unconditional DNA/aptamer language model perplexity.",
        "text_zh": (
            "generator 的第一階段是無條件 DNA/aptamer language model pretraining，用來學習核苷酸序列文法、鹼基組成與常見 motif。"
            "此階段 history 未記錄 token accuracy，因此以序列生成論文中更常見的 perplexity 作為 accuracy 的替代品質曲線；perplexity 下降代表下一個 nucleotide token 的不確定性降低。"
        ),
    },
    {
        "key": "generator_conditional",
        "title": "Generator Phase 2: Protein-conditioned Finetuning",
        "title_zh": "Generator 第二階段：蛋白條件式微調",
        "source": ROOT / "05_model_output/checkpoints" / "generator_conditional_official_v3" / "history.csv",
        "method_ref": "方法學訓練策略：第二階段加入 scorer protein tower 的 dense site embeddings，學習 p(y|G_s,L)。",
        "loss_file": "res_05_generator_conditional_loss_curve.png",
        "metric_file": "res_06_generator_conditional_perplexity_curve.png",
        "loss_keys": [("train_loss", "Training loss"), ("val_loss", "Validation loss")],
        "metric_keys": [("train_perplexity", "Training perplexity"), ("val_perplexity", "Validation perplexity")],
        "metric_name": "perplexity",
        "metric_kind": "generation_quality",
        "loss_caption": "Protein-conditioned generator training and validation loss.",
        "metric_caption": "Protein-conditioned generator perplexity.",
        "text_zh": (
            "conditional generator 是本論文主要生成模型，接收 protein site embeddings 並自回歸產生 aptamer 序列。"
            "Loss 曲線反映條件式 next-token prediction 的收斂狀態；此 checkpoint 未記錄 token accuracy，因此以 validation perplexity 作為序列生成品質曲線，說明模型在驗證資料上的生成不確定性是否下降。"
        ),
    },
    {
        "key": "generator_dpo",
        "title": "Generator Phase 3: DPO Preference Refinement",
        "title_zh": "Generator 第三階段：DPO 偏好式微調",
        "source": ROOT / "05_model_output/checkpoints" / "generator_dpo_official_v4" / "history.csv",
        "method_ref": "方法學訓練策略：第三階段使用 scorer 建立 winner--loser preference pairs，進行 DPO reward refinement。",
        "loss_file": "res_07_generator_dpo_loss_curve.png",
        "metric_file": "res_08_generator_dpo_kl_curve.png",
        "loss_keys": [("train_loss", "Training loss"), ("val_loss", "Validation loss")],
        "metric_keys": [("kl_div", "KL divergence")],
        "metric_name": "KL divergence",
        "metric_kind": "stability",
        "loss_caption": "DPO preference refinement training and validation loss.",
        "metric_caption": "DPO KL divergence relative to the reference generator.",
        "text_zh": (
            "DPO refinement 用於將 scorer 對 compatibility、specificity 與 validity 的偏好轉換為 generator 更新方向。"
            "DPO 不是分類任務，因此沒有 accuracy；此處附上 DPO loss 與 KL divergence，用於檢查偏好式更新是否逐步收斂且沒有過度偏離 reference model。"
        ),
    },
    {
        "key": "generator_diffusion",
        "title": "Optional: Diffusion Generator",
        "title_zh": "備用：Diffusion 生成器",
        "source": ROOT / "05_model_output/checkpoints" / "generator_diffusion_official_v1" / "history.csv",
        "method_ref": "備用模型：目前方法學主體未把 diffusion 列為主要 generator；若論文後續補入 diffusion 訓練，才建議放入正文。",
        "loss_file": "res_09_diffusion_generator_loss_curve.png",
        "metric_file": "res_10_diffusion_generator_token_accuracy_curve.png",
        "loss_keys": [("train_loss", "Training loss"), ("val_loss", "Validation loss")],
        "metric_keys": [("train_token_acc", "Training token accuracy"), ("val_token_acc", "Validation token accuracy")],
        "metric_name": "token accuracy",
        "metric_kind": "accuracy_optional",
        "loss_caption": "Diffusion generator denoising training and validation loss.",
        "metric_caption": "Diffusion generator token-level reconstruction accuracy.",
        "text_zh": (
            "本專案另有 diffusion generator checkpoint，且其 history 含 token accuracy。"
            "但目前方法學主體描述的是 autoregressive Transformer generator；除非第三章補寫 diffusion 模型，否則建議將此圖作為備用材料而非正文主圖。"
        ),
    },
]


def parse_value(value: str) -> float | str | None:
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return value


def load_history(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [{k: parse_value(v) for k, v in row.items()} for row in csv.DictReader(f)]


def numeric(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def series(history: list[dict[str, Any]], key: str) -> tuple[list[float], list[float]]:
    points = [
        (numeric(row, "epoch"), numeric(row, key))
        for row in history
        if numeric(row, "epoch") is not None and numeric(row, key) is not None
    ]
    return [x for x, _ in points], [y for _, y in points]


def style_axis(ax: Any, ylabel: str) -> None:
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True)


def plot_curve(history: list[dict[str, Any]], model: dict[str, Any], keys: list[tuple[str, str]], output: Path, ylabel: str, title_suffix: str) -> None:
    import matplotlib.pyplot as plt

    figure_titles = {
        ("scorer", "Loss"): "Scorer Finetune Loss",
        ("scorer", "pair accuracy"): "Scorer Finetune Accuracy",
        ("generator_lm", "Loss"): "Generator LM Pretrain Loss",
        ("generator_lm", "perplexity"): "Generator LM Pretrain Perplexity",
        ("generator_conditional", "Loss"): "Conditional Generator Loss",
        ("generator_conditional", "perplexity"): "Conditional Generator Perplexity",
        ("generator_dpo", "Loss"): "DPO Loss",
        ("generator_dpo", "KL divergence"): "DPO KL",
        ("generator_diffusion", "Loss"): "Diffusion Generator Loss",
        ("generator_diffusion", "token accuracy"): "Diffusion Generator Accuracy",
    }
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    for key, label in keys:
        xs, ys = series(history, key)
        if not xs:
            continue
        ax.plot(xs, ys, label=label, linewidth=2.0)
    ax.set_title(figure_titles.get((model["key"], title_suffix), title_suffix))
    style_axis(ax, ylabel)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def write_markdown() -> None:
    lines = [
        "# Section 4.1 Method Model Curves",
        "",
        "這裡依照方法學中實際描述的訓練模型/階段整理。每個模型至少附 loss 曲線；有 accuracy log 的模型附 accuracy，沒有 accuracy log 的生成模型則保留原始 history 中可追溯的標準品質指標，不捏造 accuracy。",
        "",
    ]
    for model in MODELS:
        lines.extend(
            [
                f"## {model['title_zh']}",
                "",
                f"- 對應方法學：{model['method_ref']}",
                f"- 資料來源：`{model['source'].relative_to(ROOT)}`",
                f"- Loss 圖：`{model['loss_file']}`",
                f"- 指標圖：`{model['metric_file']}` ({model['metric_name']})",
                "",
                f"![Loss]({model['loss_file']})",
                "",
                f"![Metric]({model['metric_file']})",
                "",
                f"**論文說明文字：** {model['text_zh']}",
                "",
            ]
        )
    (OUT_DIR / "figures_with_text.md").write_text("\n".join(lines), encoding="utf-8")


def write_tex() -> None:
    lines = [
        "% Generated by 07_validation/validation/build_thesis_4_1_method_model_curves.py",
        "% 建議取代原本 4.1 的 TikZ 示意圖。Diffusion 圖若方法學未補寫 diffusion model，建議不要放正文。",
        "",
    ]
    for idx, model in enumerate(MODELS, start=1):
        if model["key"] == "generator_diffusion":
            lines.extend(
                [
                    "% ---- Optional diffusion generator figures. Use only if diffusion is described in Chapter 3. ----",
                    "",
                ]
            )
        loss_path = (OUT_DIR / model["loss_file"]).relative_to(ROOT).as_posix()
        metric_path = (OUT_DIR / model["metric_file"]).relative_to(ROOT).as_posix()
        label_base = model["key"].replace("_", "-")
        lines.extend(
            [
                rf"\paragraph{{{model['title_zh']}}}",
                model["text_zh"],
                "",
                r"\begin{figure}[htbp]",
                r"  \centering",
                rf"  \includegraphics[width=0.72\linewidth]{{\detokenize{{{loss_path}}}}}",
                rf"  \caption{{{model['loss_caption']}}}",
                rf"  \label{{fig:{label_base}-loss}}",
                r"\end{figure}",
                "",
                r"\begin{figure}[htbp]",
                r"  \centering",
                rf"  \includegraphics[width=0.72\linewidth]{{\detokenize{{{metric_path}}}}}",
                rf"  \caption{{{model['metric_caption']}}}",
                rf"  \label{{fig:{label_base}-metric}}",
                r"\end{figure}",
                "",
            ]
        )
    (OUT_DIR / "section_4_1_method_model_curves_insert.tex").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )

    for model in MODELS:
        history = load_history(model["source"])
        plot_curve(history, model, model["loss_keys"], OUT_DIR / model["loss_file"], "Loss", "Loss")
        metric_ylabel = "Accuracy" if "accuracy" in model["metric_name"] else model["metric_name"]
        plot_curve(history, model, model["metric_keys"], OUT_DIR / model["metric_file"], metric_ylabel, model["metric_name"])

    write_markdown()
    write_tex()
    print(f"[OK] Wrote method model curves to {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
