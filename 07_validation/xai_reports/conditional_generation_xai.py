from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FIG_DPI = 300
BASES = ["A", "C", "G", "T"]


@dataclass
class ConditionalXAIResult:
    n_sequences: int
    n_positions: int
    n_residues: int
    mean_attention_entropy: float
    most_focused_position: int
    most_focused_base: str
    strongest_base_type_signal: str
    interpretation: str


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": FIG_DPI,
            "savefig.dpi": FIG_DPI,
            "axes.grid": True,
            "grid.alpha": 0.16,
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    try:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    finally:
        plt.close(fig)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    mat = np.asarray(matrix, dtype=np.float64)
    sums = mat.sum(axis=1, keepdims=True)
    sums[sums == 0.0] = 1.0
    return mat / sums


def entropy_rows(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    ent = -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
    denom = math.log(max(2, p.shape[1]))
    return ent / denom


def load_inputs(heatmaps_path: Path, sequences_path: Path, residues_path: Path) -> tuple[list[np.ndarray], list[str], list[str]]:
    heatmaps = [np.asarray(h, dtype=np.float64) for h in np.load(heatmaps_path, allow_pickle=True)]
    sequences = [line.strip().upper() for line in sequences_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    residues = [str(x) for x in np.load(residues_path, allow_pickle=True).tolist()]
    if not heatmaps:
        raise RuntimeError(f"No heatmaps found in {heatmaps_path}")
    if not sequences:
        raise RuntimeError(f"No sequences found in {sequences_path}")
    return heatmaps, sequences, residues


def build_position_table(heatmaps: list[np.ndarray], sequences: list[str], residues: list[str], top_k: int) -> pd.DataFrame:
    rows = []
    for seq_idx, heatmap in enumerate(heatmaps):
        if heatmap.ndim != 2 or heatmap.size == 0:
            continue
        sequence = sequences[min(seq_idx, len(sequences) - 1)]
        n_pos = min(len(sequence), heatmap.shape[0])
        n_res = min(len(residues), heatmap.shape[1])
        probs = normalize_rows(heatmap[:n_pos, :n_res])
        ent = entropy_rows(probs)
        for pos in range(n_pos):
            order = np.argsort(probs[pos])[::-1][:top_k]
            rows.append(
                {
                    "sequence_index": seq_idx,
                    "dna_position_1based": pos + 1,
                    "base": sequence[pos],
                    "attention_entropy": float(ent[pos]),
                    "max_attention": float(probs[pos, order[0]]) if len(order) else 0.0,
                    "top_residues": ";".join(residues[i] for i in order),
                    "top_attention_weights": ";".join(f"{float(probs[pos, i]):.4f}" for i in order),
                    "interpretation": (
                        "lower entropy means this generated base is conditioned on a narrower protein-residue subset"
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_base_type_tables(heatmaps: list[np.ndarray], sequences: list[str], residues: list[str], top_k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    profiles = []
    top_rows = []
    n_res = min(len(residues), min(h.shape[1] for h in heatmaps if h.ndim == 2))
    for base in BASES:
        collected = []
        for seq_idx, heatmap in enumerate(heatmaps):
            if heatmap.ndim != 2 or heatmap.size == 0:
                continue
            sequence = sequences[min(seq_idx, len(sequences) - 1)]
            n_pos = min(len(sequence), heatmap.shape[0])
            probs = normalize_rows(heatmap[:n_pos, :n_res])
            for pos in range(n_pos):
                if sequence[pos] == base:
                    collected.append(probs[pos])
        if not collected:
            continue
        mean_profile = np.vstack(collected).mean(axis=0)
        entropy = float(entropy_rows(mean_profile.reshape(1, -1))[0])
        for i, value in enumerate(mean_profile):
            profiles.append(
                {
                    "base": base,
                    "residue_index": i,
                    "residue_label": residues[i],
                    "mean_attention": float(value),
                    "base_attention_entropy": entropy,
                    "n_positions": len(collected),
                }
            )
        top = np.argsort(mean_profile)[::-1][:top_k]
        for rank, i in enumerate(top, start=1):
            top_rows.append(
                {
                    "base": base,
                    "rank": rank,
                    "residue_index": int(i),
                    "residue_label": residues[i],
                    "mean_attention": float(mean_profile[i]),
                    "base_attention_entropy": entropy,
                    "n_positions": len(collected),
                }
            )
    return pd.DataFrame(profiles), pd.DataFrame(top_rows)


def plot_base_type_top_residues(top_df: pd.DataFrame, out_path: Path) -> None:
    if top_df.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=False)
    axes_flat = axes.ravel()
    colors = {"A": "#3465A4", "C": "#00876C", "G": "#C1272D", "T": "#7A5195"}
    for ax, base in zip(axes_flat, BASES):
        sub = top_df[top_df["base"] == base].sort_values("rank", ascending=False)
        if sub.empty:
            ax.axis("off")
            continue
        ax.barh(sub["residue_label"], sub["mean_attention"], color=colors[base])
        ax.set_title(f"Base {base}: top attended residues")
        ax.set_xlabel("Mean normalized attention")
    fig.suptitle("Base-Type Cross-Attention Profiles", fontweight="bold")
    save_figure(fig, out_path)


def plot_position_heatmap(position_df: pd.DataFrame, residues: list[str], out_path: Path) -> None:
    if position_df.empty:
        return
    first_seq = position_df[position_df["sequence_index"] == position_df["sequence_index"].min()].copy()
    labels = [f"{int(r.dna_position_1based)}:{r.base}" for r in first_seq.itertuples()]
    top_labels = []
    vals = []
    for row in first_seq.itertuples():
        residue_items = str(row.top_residues).split(";")
        weight_items = [float(x) for x in str(row.top_attention_weights).split(";") if x]
        top_labels.append(residue_items[0] if residue_items else "")
        vals.append(weight_items[0] if weight_items else 0.0)
    fig, ax = plt.subplots(figsize=(max(8, len(vals) * 0.22), 4.5))
    ax.plot(range(1, len(vals) + 1), vals, color="#C1272D", linewidth=2.0)
    ax.scatter(range(1, len(vals) + 1), vals, color="#C1272D", s=20)
    ax.set_xticks(range(1, len(vals) + 1))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel("Top residue attention")
    ax.set_xlabel("Generated DNA position")
    ax.set_title("Per-Base Strongest Protein-Residue Conditioning")
    for i, label in enumerate(top_labels, start=1):
        if i % max(1, len(vals) // 12) == 0:
            ax.text(i, vals[i - 1], label, rotation=45, fontsize=7, ha="left", va="bottom")
    save_figure(fig, out_path)


def plot_entropy(position_df: pd.DataFrame, out_path: Path) -> None:
    if position_df.empty:
        return
    mean_df = position_df.groupby("dna_position_1based", as_index=False)["attention_entropy"].mean()
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(mean_df["dna_position_1based"], mean_df["attention_entropy"], color="#00876C", linewidth=2.0)
    ax.fill_between(mean_df["dna_position_1based"], mean_df["attention_entropy"], 0.0, color="#00876C", alpha=0.16)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Generated DNA position")
    ax.set_ylabel("Normalized attention entropy")
    ax.set_title("Protein-Conditioning Specificity by DNA Position")
    save_figure(fig, out_path)


def write_report_legacy(out_dir: Path, result: ConditionalXAIResult) -> None:
    lines = [
        "# Conditional Generation XAI Report",
        "",
        "## Core Question",
        "",
        "條件式生成 XAI 要回答的核心問題不是「分數為何高」，而是：",
        "",
        "> 蛋白質表面的哪些結構/化學訊號，驅動了 DNA 序列中每個鹼基的選擇？",
        "",
        "## Causal Chain Being Explained",
        "",
        "```text",
        "protein site graph",
        "  -> frozen protein tower / site encoder",
        "  -> site embedding",
        "  -> generator cross-attention",
        "  -> token-by-token DNA generation",
        "  -> candidate sequence",
        "```",
        "",
        "## What This Artifact-Level Analysis Does",
        "",
        "- Reads saved generator cross-attention heatmaps.",
        "- Builds a per-DNA-position explanation table.",
        "- Groups attention patterns by generated base type A/C/G/T.",
        "- Measures attention entropy to identify strongly conditioned DNA positions.",
        "- Produces figures for oral defense and follow-up mechanistic analysis.",
        "",
        "## Summary",
        "",
        f"- Number of generated sequences: {result.n_sequences}",
        f"- Number of analyzed DNA positions: {result.n_positions}",
        f"- Number of protein residues: {result.n_residues}",
        f"- Mean attention entropy: {result.mean_attention_entropy:.3f}",
        f"- Most focused position: {result.most_focused_position} ({result.most_focused_base})",
        f"- Strongest base-type signal: {result.strongest_base_type_signal}",
        "",
        "## Figures",
        "",
        "![Base-type attention profiles](figures/base_type_attention_profiles.png)",
        "",
        "![Per-base strongest residue conditioning](figures/per_base_top_attention.png)",
        "",
        "![Attention entropy by position](figures/conditioning_entropy_by_position.png)",
        "",
        "## Biological Interpretation",
        "",
        "If G positions consistently attend to a distinct subset of residues, this suggests that the generator's G-rich behavior may be partly protein-conditioned.",
        "If base-type profiles are weak or nearly identical, the G/T-rich behavior may be driven more by sequence prior than by site-specific conditioning.",
        "",
        "## Important Limitation",
        "",
        "Cross-attention is information routing, not causal proof. Stronger evidence requires residue ablation, null-site embedding comparison, DPO policy/reference log-ratio, and downstream structural validation.",
        "",
    ]
    (out_dir / "Conditional_Generation_XAI_Report.md").write_text("\n".join(lines), encoding="utf-8")


def write_report(out_dir: Path, result: ConditionalXAIResult) -> None:
    lines = [
        "# Conditional Generation XAI Report",
        "",
        "## Core Question",
        "",
        "條件式生成 XAI 要回答的核心問題不是「為什麼分數高」，而是：",
        "",
        "> 蛋白質表面的哪些結構或化學性質，驅動 DNA 序列中每一個鹼基的選擇？",
        "",
        "## Causal Chain Being Explained",
        "",
        "```text",
        "protein site graph",
        "  -> frozen Protein Tower / site encoder",
        "  -> site embedding",
        "  -> generator cross-attention",
        "  -> token-by-token DNA generation",
        "  -> candidate sequence",
        "```",
        "",
        "## What This Analysis Does",
        "",
        "- 讀取既有 generator cross-attention heatmaps。",
        "- 建立每個 DNA 位置的解釋表。",
        "- 依照生成鹼基 A/C/G/T 分組，分析不同鹼基是否注意不同 protein residues。",
        "- 使用 attention entropy 找出 protein conditioning 較集中的 DNA 位置。",
        "- 產生可放入口試或論文簡報的圖表。",
        "",
        "## Summary",
        "",
        "| Item | Value |",
        "|---|---:|",
        f"| Generated sequences | {result.n_sequences} |",
        f"| Analyzed DNA positions | {result.n_positions} |",
        f"| Protein residues | {result.n_residues} |",
        f"| Mean attention entropy | {result.mean_attention_entropy:.3f} |",
        f"| Most focused position | {result.most_focused_position} |",
        f"| Most focused base | {result.most_focused_base} |",
        f"| Strongest base-type signal | {result.strongest_base_type_signal} |",
        "",
        "## Figures",
        "",
        "![Base-type attention profiles](figures/base_type_attention_profiles.png)",
        "",
        "**Interpretation:** 這張圖比較生成 A/C/G/T 時，平均最常被注意到的 protein residues。目前若四種鹼基的 top residues 高度重疊，代表 generator 較像讀取共享的 site-level context，而不是對每種鹼基形成非常明確不同的 residue rule。",
        "",
        "![Per-base strongest residue conditioning](figures/per_base_top_attention.png)",
        "",
        "**Interpretation:** 這張圖顯示每個 DNA 位置最強的 protein-residue conditioning。反覆出現的 residues 可作為後續 residue ablation 的優先測試對象。",
        "",
        "![Attention entropy by position](figures/conditioning_entropy_by_position.png)",
        "",
        "**Interpretation:** Entropy 越低代表該 DNA 位置越集中讀取少數 protein residues。目前若平均 entropy 接近 1，表示 attention 整體偏廣，因此需搭配介入實驗才能支持 causal claim。",
        "",
        "## Biological Interpretation",
        "",
        "如果某些鹼基，例如 G 或 T，穩定地注意特定帶正電、表面暴露或幾何上可接觸的 residues，表示 generator 的 G/T-rich behavior 可能部分由 protein surface conditioning 驅動。",
        "",
        "如果不同鹼基的 attention profile 高度相似，則代表目前的 G/T-rich pattern 可能更多來自 DNA language-model prior 或資料分布偏差。",
        "",
        "## Important Limitation",
        "",
        "Cross-attention 是 information routing，不是 causal proof。更強的證據需要 residue ablation、conditioned vs null embedding generation、site embedding probing、DPO token log-ratio，以及 downstream docking / structural validation。",
        "",
    ]
    (out_dir / "Conditional_Generation_XAI_Report.md").write_text("\n".join(lines), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze conditional-generator XAI from saved cross-attention artifacts.")
    parser.add_argument("--heatmaps", default="explainable/02_generator_attention/heatmaps.npy")
    parser.add_argument("--sequences", default="explainable/02_generator_attention/sequences.txt")
    parser.add_argument("--residues", default="explainable/02_generator_attention/residue_labels.npy")
    parser.add_argument("--output-dir", default="07_validation/xai_reports/outputs/conditional_generation_xai")
    parser.add_argument("--top-k", type=int, default=5)
    return parser


def main(args: argparse.Namespace | None = None) -> Path:
    parser = build_arg_parser()
    ns = parser.parse_args() if args is None else args
    set_style()
    out_dir = Path(ns.output_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    heatmaps, sequences, residues = load_inputs(Path(ns.heatmaps), Path(ns.sequences), Path(ns.residues))
    position_df = build_position_table(heatmaps, sequences, residues, top_k=int(ns.top_k))
    profile_df, top_df = build_base_type_tables(heatmaps, sequences, residues, top_k=int(ns.top_k))
    position_df.to_csv(out_dir / "tables" / "per_position_generation_explanation.csv", index=False, encoding="utf-8-sig")
    profile_df.to_csv(out_dir / "tables" / "base_type_attention_profiles.csv", index=False, encoding="utf-8-sig")
    top_df.to_csv(out_dir / "tables" / "base_type_top_residues.csv", index=False, encoding="utf-8-sig")

    plot_base_type_top_residues(top_df, out_dir / "figures" / "base_type_attention_profiles.png")
    plot_position_heatmap(position_df, residues, out_dir / "figures" / "per_base_top_attention.png")
    plot_entropy(position_df, out_dir / "figures" / "conditioning_entropy_by_position.png")

    most_focused = position_df.sort_values("attention_entropy", ascending=True).iloc[0]
    base_signal = (
        top_df.groupby("base")["mean_attention"].max().sort_values(ascending=False).index[0]
        if not top_df.empty
        else "NA"
    )
    result = ConditionalXAIResult(
        n_sequences=len(sequences),
        n_positions=int(len(position_df)),
        n_residues=len(residues),
        mean_attention_entropy=float(position_df["attention_entropy"].mean()) if not position_df.empty else float("nan"),
        most_focused_position=int(most_focused["dna_position_1based"]),
        most_focused_base=str(most_focused["base"]),
        strongest_base_type_signal=str(base_signal),
        interpretation=(
            "This artifact-level analysis explains token generation by grouping cross-attention by DNA position and base type."
        ),
    )
    (out_dir / "summary.json").write_text(json.dumps(asdict(result), indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(out_dir, result)
    print(f"Conditional generation XAI written to: {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
