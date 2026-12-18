"""Renderers for generator cross-attention heatmaps."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.xai.visualization.style import save_figure, set_publication_style

CMAP = "YlOrRd"


def normalize_rows(heatmap: np.ndarray) -> np.ndarray:
    """Normalize each DNA-position row to sum to 1."""
    h = np.asarray(heatmap, dtype=np.float32)
    sums = h.sum(axis=1, keepdims=True)
    sums[sums == 0] = 1.0
    return h / sums


def plot_single_heatmap(heatmap, sequence, residue_labels, title, output_path):
    """Render one DNA-position x residue attention heatmap."""
    import matplotlib.pyplot as plt

    set_publication_style()
    heatmap = normalize_rows(heatmap)
    dna_len, n_res = heatmap.shape
    dna_labels = list(str(sequence)[:dna_len])
    if len(dna_labels) < dna_len:
        dna_labels.extend(["?"] * (dna_len - len(dna_labels)))
    fig, ax = plt.subplots(figsize=(max(10, n_res * 0.25), max(5, dna_len * 0.28)))
    im = ax.imshow(heatmap, aspect="auto", cmap=CMAP, vmin=0.0, vmax=max(float(heatmap.max()), 1e-6))
    ax.set_yticks(range(dna_len))
    ax.set_yticklabels([f"{i + 1}:{b}" for i, b in enumerate(dna_labels)], fontsize=7)
    step = 1 if n_res <= 40 else max(1, n_res // 24)
    xticks = list(range(0, n_res, step))
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(residue_labels[i]) for i in xticks], rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Protein Binding Site Residue")
    ax.set_ylabel("Generated DNA Position")
    ax.set_title(title, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax, shrink=0.65, pad=0.02)
    cbar.set_label("Normalized Attention Weight")
    for dna_pos, res_pos in enumerate(np.argmax(heatmap, axis=1)):
        ax.add_patch(plt.Rectangle((res_pos - 0.5, dna_pos - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=1.0))
    save_figure(fig, output_path, formats=(Path(output_path).suffix.lstrip(".") or "png",))


def plot_mean_heatmap(heatmaps, sequences, residue_labels, output_path):
    """Render mean attention across generated sequences."""
    min_len = min(h.shape[0] for h in heatmaps)
    min_res = min(h.shape[1] for h in heatmaps)
    mean_heatmap = np.stack([h[:min_len, :min_res] for h in heatmaps], axis=0).mean(axis=0)
    plot_single_heatmap(
        mean_heatmap,
        sequences[0][:min_len] if sequences else "",
        residue_labels[:min_res],
        "Generator Cross-Attention (Mean over Generated Sequences)",
        output_path,
    )


def plot_residue_importance_bar(heatmaps, residue_labels, output_path):
    """Render top residues by mean cross-attention weight."""
    import matplotlib.pyplot as plt

    set_publication_style()
    min_res = min(h.shape[1] for h in heatmaps)
    weights = np.concatenate([normalize_rows(h[:, :min_res]) for h in heatmaps], axis=0).mean(axis=0)
    top = np.argsort(weights)[::-1][: min(20, len(weights))]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(top)), weights[top], color="#E84B3C", edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels([str(residue_labels[i]) for i in top], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Mean Cross-Attention Weight")
    ax.set_title("Top Protein Residues Driving Aptamer Generation", fontweight="bold")
    save_figure(fig, output_path, formats=(Path(output_path).suffix.lstrip(".") or "png",))


def render_generator_attention_figures(
    heatmaps: list[np.ndarray],
    sequences: list[str],
    residue_labels: list[str],
    output_dir: str | Path,
) -> list[Path]:
    """Render the existing generator attention figure set."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_single_heatmap(
        heatmaps[0],
        sequences[0],
        residue_labels,
        f"Generator Cross-Attention Map\nSequence: {sequences[0][:20]}...",
        out_dir / "cross_attn_seq1.png",
    )
    plot_mean_heatmap(heatmaps, sequences, residue_labels, out_dir / "cross_attn_mean.png")
    plot_residue_importance_bar(heatmaps, residue_labels, out_dir / "cross_attn_residue_importance.png")
    return [
        out_dir / "cross_attn_seq1.png",
        out_dir / "cross_attn_mean.png",
        out_dir / "cross_attn_residue_importance.png",
    ]
