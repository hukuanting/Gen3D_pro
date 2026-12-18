"""Render paired Brier differences from the aggregate report, with no source table access."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt


HERE = Path(__file__).resolve().parent


def draw():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((s for s in ("Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans HK",
                               "PingFang TC", "Microsoft YaHei") if s in fonts), None)
    if family is None:
        raise RuntimeError("A Traditional Chinese font is required to reproduce the chart.")
    plt.rcParams.update({"font.family": [family, "DejaVu Sans"], "axes.unicode_minus": False})
    study = json.loads((HERE / "results.json").read_text(encoding="ascii"))
    transfer = json.loads((HERE / "transfer_results.json").read_text(encoding="ascii"))
    if study["source_sha256"] != transfer["source_sha256"] or study["code_sha256"] != transfer["study_sha256"]:
        raise ValueError("Analysis versions differ")
    ink, muted, teal, plum = "#102f41", "#436073", "#006c72", "#633f92"
    fig = plt.figure(figsize=(12, 7.25), facecolor="white")
    write = fig.text
    write(.045, .937, "文獻收錄偏差   /   UTexas", color=teal, fontsize=12, weight="bold")
    write(.045, .865, "出版資訊能預測 Kd 欄位是否有數值嗎？", fontsize=22, color=ink, weight="bold")
    write(.045, .81, "橫軸是兩組模型的 Brier 分數差。正值代表第一組誤差較大，線段表示按文獻重抽樣的 95% 區間。",
          fontsize=11, color=muted)

    def panel(bottom, height, title, entries, color):
        write(.045, bottom + height + .025, title, color=ink, fontsize=13, weight="bold")
        write(.765, bottom + height + .025, "差值      [ 2.5%, 97.5% ]", color=muted, fontsize=10)
        ax = fig.add_axes([.305, bottom, .425, height])
        ax.set(xlim=(-.08, .09), ylim=(-.5, len(entries) - .5))
        ax.set_xticks([-.08, -.04, 0, .04, .08], ["-0.08", "-0.04", "0", "+0.04", "+0.08"])
        ax.tick_params(axis="x", length=0, labelsize=10, pad=4, colors=muted)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#dbe5ec", linewidth=.9)
        ax.axvline(0, color=ink, lw=1.3, linestyle=(0, (3, 3)))
        for index, (label, stats) in enumerate(entries):
            y = len(entries) - 1 - index
            pos = bottom + height * (y+.5)/len(entries)
            val = stats.get("mean_difference", stats.get("difference"))
            lo, hi = stats["lower"], stats["upper"]
            write(.045, pos, label, fontsize=11, color=ink, va="center")
            ax.plot([lo, hi], [y, y], color=color, linewidth=2.4, solid_capstyle="round")
            ax.scatter([val], [y], color=color, s=86, zorder=3, edgecolors="white", linewidth=1.2)
            write(.765, pos, f"{val:+.4f}  [{lo:+.4f}, {hi:+.4f}]", family="DejaVu Sans Mono",
                  fontsize=10, color=ink, va="center")

    baseline = transfer["post_hoc_thrombin_contrasts_minus_R1"]
    panel(.435, .265, "A    Human thrombin  ．  各輪減去固定比例基準 R1，7 篇文獻",
          [(name, baseline[key]) for key, name in zip(
              ("R2", "R3", "R4", "R5"), ("R2    年份", "R3    期刊", "R4    每篇收錄筆數", "R5    三者合併"))], teal)
    entries = []
    for key in ("ssDNA_to_ssRNA", "ssRNA_to_ssDNA"):
        block = transfer["transfer"][key]
        label = key.replace("_to_", " → ") + f'   ({block["test"]["publications"]} 篇)'
        entries.append((label, block["paired_source_R5_minus"]["destination_R5"]))
    panel(.153, .135, "B    跨材料  ．  以來源材料訓練的 R5 減去以目的材料訓練的 R5", entries, plum)
    write(.045, .045, "兩組均為探索性比較。分數只反映欄位收錄情形，無法用來判斷親和力、位點專一性或生成品質。",
          fontsize=10.5, color=muted)
    fig.savefig(HERE / "reporting_bias.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw()
