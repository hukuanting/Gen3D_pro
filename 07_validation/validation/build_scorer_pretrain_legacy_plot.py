from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "09_publication/thesis_assets" / "section_4_1_generation_model" / "method_model_curves"

# Digitized approximately from the legacy screenshot:
# messageImage_1782202363941.jpg
LEGACY_POINTS = [
    {"epoch": 1, "train_loss": 1.36, "val_loss": 0.92},
    {"epoch": 2, "train_loss": 1.17, "val_loss": 0.72},
    {"epoch": 3, "train_loss": 1.03, "val_loss": 0.65},
    {"epoch": 4, "train_loss": 0.94, "val_loss": 0.62},
    {"epoch": 5, "train_loss": 0.89, "val_loss": 0.60},
    {"epoch": 6, "train_loss": 0.85, "val_loss": 0.60},
    {"epoch": 7, "train_loss": 0.82, "val_loss": 0.60},
    {"epoch": 8, "train_loss": 0.79, "val_loss": 0.60},
    {"epoch": 9, "train_loss": 0.76, "val_loss": 0.60},
    {"epoch": 10, "train_loss": 0.74, "val_loss": 0.61},
    {"epoch": 11, "train_loss": 0.71, "val_loss": 0.62},
    {"epoch": 12, "train_loss": 0.69, "val_loss": 0.61},
    {"epoch": 13, "train_loss": 0.67, "val_loss": 0.62},
    {"epoch": 14, "train_loss": 0.66, "val_loss": 0.63},
    {"epoch": 15, "train_loss": 0.63, "val_loss": 0.63},
    {"epoch": 16, "train_loss": 0.61, "val_loss": 0.63},
    {"epoch": 17, "train_loss": 0.59, "val_loss": 0.63},
    {"epoch": 18, "train_loss": 0.59, "val_loss": 0.63},
]


def write_csv(output: Path) -> None:
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(LEGACY_POINTS)


def plot_curve(png_path: Path, pdf_path: Path) -> None:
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

    epochs = [row["epoch"] for row in LEGACY_POINTS]
    train_loss = [row["train_loss"] for row in LEGACY_POINTS]
    val_loss = [row["val_loss"] for row in LEGACY_POINTS]

    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    ax.plot(epochs, train_loss, label="Training loss", linewidth=2.2, color="#1f77b4")
    ax.plot(epochs, val_loss, label="Validation loss", linewidth=2.2, color="#ff7f0e")
    ax.set_title("Scorer Pretrain Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xlim(1, 18)
    ax.set_ylim(0.5, 1.45)
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, loc="upper right")

    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)


def write_note(output: Path) -> None:
    png_rel = (OUT_DIR / "res_00_scorer_pretrain_legacy_loss_curve.png").relative_to(ROOT).as_posix()
    pdf_rel = (OUT_DIR / "res_00_scorer_pretrain_legacy_loss_curve.pdf").relative_to(ROOT).as_posix()
    csv_rel = (OUT_DIR / "scorer_pretrain_legacy_reconstructed.csv").relative_to(ROOT).as_posix()

    text = f"""# Scorer Pretrain Legacy Figure

這張圖是由舊版 `Discriminator pretrain` 截圖近似重建，用來補上方法學中 scorer pretraining 的 loss curve。論文第三章以 `Scorer--Generator` 作為主架構名稱，因此圖題與正文建議統一使用 `Scorer`；`discriminator` 僅作為功能描述或首次出現時的括號說明。因為目前工作區沒有找到對應的原始 `history.csv`、`history.json` 或 checkpoint，正文或圖說建議標註為舊訓練紀錄重建圖，不建議用它回報精確最佳 epoch 或精確最小 validation loss。

- PNG: `{png_rel}`
- PDF: `{pdf_rel}`
- Reconstructed data: `{csv_rel}`

建議放在 4.1 的文字：

scorer pretraining 的 loss curve 顯示模型在前數個 epoch 快速降低訓練與驗證損失，之後 validation loss 約在 0.6 附近進入平台期。此趨勢表示 pretraining 階段已學到 protein site--aptamer pair 的基本相容性判別訊號，可作為後續 finetuning 與 generator 條件訊號的初始化基礎。然而，由於目前僅保存舊版圖檔而非完整訓練 history，此圖主要用於呈現訓練收斂趨勢，不用於精確比較最佳 epoch。

LaTeX 片段：

```tex
\\begin{{figure}}[htbp]
  \\centering
  \\includegraphics[width=0.72\\linewidth]{{\\detokenize{{{png_rel}}}}}
  \\caption{{Scorer pretraining loss reconstructed from the legacy training record.}}
  \\label{{fig:scorer-pretrain-legacy-loss}}
\\end{{figure}}
```
"""
    output.write_text(text, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "scorer_pretrain_legacy_reconstructed.csv")
    plot_curve(
        OUT_DIR / "res_00_scorer_pretrain_legacy_loss_curve.png",
        OUT_DIR / "res_00_scorer_pretrain_legacy_loss_curve.pdf",
    )
    write_note(OUT_DIR / "scorer_pretrain_legacy_note.md")
    print(f"[OK] Wrote scorer pretrain legacy assets to {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
