"""
DNA Encoder Latent Space — t-SNE 3D Publication Figures.

Outputs (under explainable/03_dna_latent_space/):
  figures/dna_tsne3d_main.png          — single best-angle 3D scatter (paper / PPT)
  figures/dna_tsne3d_multiview.png     — 2×2 panel of four viewing angles
  figures/dna_tsne3d_kd.png            — Thrombin Kd coloured on same 3D projection
  tables/dna_tsne3d_embeddings.csv

Only three target classes are coloured:
  • Thrombin  (red star)
  • Top-1 non-Thrombin target  (blue circle)
  • Top-2 non-Thrombin target  (green square)
  • Everything else            (light grey, background)

Embeddings are cached under .cache/ — re-encoding is skipped on reruns.

Usage:
    python explainable/03_dna_latent_space/visualize_dna_latent_space.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401 – registers projection
from sklearn.manifold import TSNE

from scripts.modeling.config.model_config import FinetuneRunConfig
from scripts.modeling.data.sequence_utils import encode_dna_sequence, compute_folding_features
from scripts.modeling.data.collators import _pad_tokens, _stack_varlen
from scripts.modeling.models.dual_tower import DualTowerModel
from scripts.modeling.utils.checkpoint import load_checkpoint, restore_models


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Config:
    scorer_ckpt: Path = ROOT.parents[1] / "05_model_output/checkpoints" / "finetune_all_official_v6" / "best.pt"
    metadata_csv: Path = (
        ROOT.parents[1] / "03_training_data/finetune" / "metadata.csv"
    )
    graph_dir: Path = (
        ROOT.parents[1] / "03_training_data/finetune" / "graphs"
    )
    out_dir: Path = Path(__file__).resolve().parent
    seed: int = 42
    batch_size: int = 64
    # t-SNE
    tsne_perplexity: Optional[int] = None   # auto: min(30, max(5, n//5))
    tsne_max_iter: int = 1000
    # 3D view angles: (elev, azim) pairs used in the multi-view panel
    view_angles: list = field(default_factory=lambda: [
        (25, -60),    # perspective — best single-view
        (90,  -90),   # top-down (XY plane)
        (0,   -90),   # front (XZ plane)
        (0,     0),   # side (YZ plane)
    ])
    view_labels: list = field(default_factory=lambda: [
        "Perspective", "Top view", "Front view", "Side view"
    ])
    # Palette — three highlighted classes only
    color_thrombin: str = "#E53935"
    color_thrombin_edge: str = "#B71C1C"
    color_top1: str = "#1E88E5"           # blue
    color_top1_edge: str = "#0D47A1"
    color_top2: str = "#43A047"           # green
    color_top2_edge: str = "#1B5E20"
    color_bg: str = "#4b4e4f"             # light blue-grey background

    @property
    def fig_dir(self) -> Path:
        return self.out_dir / "figures"

    @property
    def table_dir(self) -> Path:
        return self.out_dir / "tables"

    @property
    def cache_dir(self) -> Path:
        return self.out_dir / ".cache"


CFG = Config()


# ---------------------------------------------------------------------------
# Publication style
# ---------------------------------------------------------------------------

def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


# ---------------------------------------------------------------------------
# Embedding cache
# ---------------------------------------------------------------------------

def _cache_key(sequences: list[str]) -> str:
    seq_hash = hashlib.sha256("".join(sequences).encode()).hexdigest()[:16]
    mtime = CFG.scorer_ckpt.stat().st_mtime if CFG.scorer_ckpt.exists() else "0"
    return f"{mtime}_{seq_hash}"


def load_cached(sequences: list[str], tag: str) -> Optional[np.ndarray]:
    CFG.cache_dir.mkdir(parents=True, exist_ok=True)
    path = CFG.cache_dir / f"emb_{tag}_{_cache_key(sequences)}.npy"
    if path.exists():
        print(f"  [cache] {path.name}")
        return np.load(str(path))
    return None


def save_cached(embs: np.ndarray, sequences: list[str], tag: str) -> None:
    path = CFG.cache_dir / f"emb_{tag}_{_cache_key(sequences)}.npy"
    np.save(str(path), embs)
    print(f"  [cache] saved to {path.name}")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def load_scorer(device: torch.device) -> DualTowerModel:
    ckpt = load_checkpoint(CFG.scorer_ckpt, device)
    if not ckpt:
        raise FileNotFoundError(CFG.scorer_ckpt)
    cfg = FinetuneRunConfig.from_dict(ckpt.get("config", {}))
    model = DualTowerModel(cfg.protein, cfg.dna, cfg.heads).to(device)
    restore_models(
        ckpt,
        protein_tower=model.protein_tower,
        dna_tower=model.dna_tower,
        compat_head=model.compat_head,
        kd_head=model.kd_head,
        struct_head=model.struct_head,
        seq_map_site_proj=model.seq_map_site_proj,
        seq_map_key_proj=model.seq_map_key_proj,
        strict=True,
    )
    model.eval()
    print(f"  Loaded {CFG.scorer_ckpt.name}  dna_tower.out_dim={model.dna_tower.out_dim}")
    return model


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_metadata() -> pd.DataFrame:
    df = pd.read_csv(CFG.metadata_csv)

    def _resolve(row):
        local = CFG.graph_dir / Path(str(row["graph_path"])).name
        if local.exists():
            return str(local)
        if Path(str(row["graph_path"])).exists():
            return str(row["graph_path"])
        return ""

    df["graph_path_resolved"] = df.apply(_resolve, axis=1)
    df = df[df["graph_path_resolved"].str.len() > 0].copy()
    df["target_clean"] = df["target_name"].astype(str).str.strip()
    df["is_thrombin"] = df["target_clean"].str.contains("thrombin", case=False, na=False)
    df["kd_float"] = pd.to_numeric(df["kd_nm"], errors="coerce")
    df["seq"] = df["aptamer_sequence_model"].astype(str).str.strip().str.upper()
    df = df[df["seq"].str.len() > 0].copy()

    print(f"  Sequences : {len(df)}")
    print(f"  Thrombin  : {df['is_thrombin'].sum()}")
    print(f"  Targets   : {df['target_clean'].nunique()}")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def encode(
    model: DualTowerModel,
    sequences: list[str],
    device: torch.device,
    tag: str = "real",
) -> np.ndarray:
    cached = load_cached(sequences, tag)
    if cached is not None:
        return cached
    all_embs = []
    for i in tqdm(range(0, len(sequences), CFG.batch_size),
                  desc=f"  encoding [{tag}]", unit="batch"):
        batch = sequences[i : i + CFG.batch_size]
        toks, lens = _pad_tokens([encode_dna_sequence(s) for s in batch])
        fold = _stack_varlen([compute_folding_features(s) for s in batch])
        toks, lens, fold = toks.to(device), lens.to(device), fold.to(device)
        with torch.no_grad():
            emb, _, _ = model.dna_tower.encode(toks, lens, fold, return_attn=False)
        all_embs.append(emb.cpu().numpy())
    embs = np.concatenate(all_embs, axis=0)
    save_cached(embs, sequences, tag)
    return embs


# ---------------------------------------------------------------------------
# Target assignment — exactly 3 highlighted classes
# ---------------------------------------------------------------------------

def build_class_info(df: pd.DataFrame) -> dict:
    """
    Identifies the top-2 non-Thrombin targets by count.
    Returns masks and labels for all four groups.
    """
    non_thrombin_counts = (
        df.loc[~df["is_thrombin"], "target_clean"].value_counts()
    )
    top1_name = non_thrombin_counts.index[0]
    top2_name = non_thrombin_counts.index[1]

    mask_thrombin = df["is_thrombin"].values
    mask_top1 = (df["target_clean"] == top1_name).values & ~mask_thrombin
    mask_top2 = (df["target_clean"] == top2_name).values & ~mask_thrombin
    mask_bg = ~mask_thrombin & ~mask_top1 & ~mask_top2

    def short(s: str) -> str:
        return (s[:32] + "…") if len(s) > 32 else s

    return {
        "mask_bg":       mask_bg,
        "mask_top1":     mask_top1,
        "mask_top2":     mask_top2,
        "mask_thrombin": mask_thrombin,
        "top1_name":     top1_name,
        "top2_name":     top2_name,
        "top1_label":    short(top1_name),
        "top2_label":    short(top2_name),
    }


def build_legend(ci: dict) -> list[Line2D]:
    return [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CFG.color_bg,
               markersize=6, label="Other aptamers", markeredgewidth=0),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CFG.color_top1,
               markersize=7, label=ci["top1_label"],
               markeredgecolor=CFG.color_top1_edge, markeredgewidth=0.6),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=CFG.color_top2,
               markersize=7, label=ci["top2_label"],
               markeredgecolor=CFG.color_top2_edge, markeredgewidth=0.6),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=CFG.color_thrombin,
               markersize=11, label="Thrombin",
               markeredgecolor=CFG.color_thrombin_edge, markeredgewidth=0.6),
    ]


# ---------------------------------------------------------------------------
# 3D axis styling
# ---------------------------------------------------------------------------

def _style_ax3d(ax: "Axes3D", elev: int, azim: int) -> None:
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("t-SNE-1", fontsize=9, labelpad=4)
    ax.set_ylabel("t-SNE-2", fontsize=9, labelpad=4)
    ax.set_zlabel("t-SNE-3", fontsize=9, labelpad=4)
    ax.tick_params(labelsize=7)
    for pane, color in [
        (ax.xaxis.pane, (0.96, 0.96, 0.97, 1.0)),
        (ax.yaxis.pane, (0.94, 0.94, 0.96, 1.0)),
        (ax.zaxis.pane, (0.92, 0.92, 0.94, 1.0)),
    ]:
        pane.fill = True
        pane.set_facecolor(color)
        pane.set_edgecolor("#cccccc")
    ax.grid(True, linewidth=0.3, color="#dddddd")


def _scatter3(ax: "Axes3D", coords: np.ndarray, ci: dict) -> None:
    """Draw four layers: background → top1 → top2 → thrombin."""
    # Background
    ax.scatter(
        coords[ci["mask_bg"], 0], coords[ci["mask_bg"], 1], coords[ci["mask_bg"], 2],
        c=CFG.color_bg, s=6, alpha=0.5, depthshade=True,
        edgecolors="none", rasterized=True, zorder=1,
    )
    # Top-1 (blue circles)
    ax.scatter(
        coords[ci["mask_top1"], 0], coords[ci["mask_top1"], 1], coords[ci["mask_top1"], 2],
        c=CFG.color_top1, s=22, alpha=0.90, depthshade=True,
        edgecolors=CFG.color_top1_edge, linewidths=0.3, rasterized=True, zorder=3,
    )
    # Top-2 (green squares)
    ax.scatter(
        coords[ci["mask_top2"], 0], coords[ci["mask_top2"], 1], coords[ci["mask_top2"], 2],
        c=CFG.color_top2, s=22, alpha=0.90, marker="s", depthshade=True,
        edgecolors=CFG.color_top2_edge, linewidths=0.3, rasterized=True, zorder=3,
    )
    # Thrombin (red stars, no depthshade so they always pop)
    ax.scatter(
        coords[ci["mask_thrombin"], 0],
        coords[ci["mask_thrombin"], 1],
        coords[ci["mask_thrombin"], 2],
        c=CFG.color_thrombin, s=75, alpha=0.97, marker="*", depthshade=False,
        edgecolors=CFG.color_thrombin_edge, linewidths=0.5, zorder=5,
    )


# ---------------------------------------------------------------------------
# Figure 1 — single best-angle (main paper figure)
# ---------------------------------------------------------------------------

def plot_main(coords: np.ndarray, ci: dict, save_path: Path) -> None:
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    _scatter3(ax, coords, ci)
    _style_ax3d(ax, *CFG.view_angles[0])


    ax.set_title("DNA Encoder Latent Space (t-SNE 3D)",
                 fontweight="bold", pad=14, fontsize=13)
    ax.legend(
        handles=build_legend(ci), loc="upper left",
        frameon=True, framealpha=0.92, edgecolor="#cccccc",
        fancybox=False, fontsize=8.5, bbox_to_anchor=(0.01, 0.99),
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


# ---------------------------------------------------------------------------
# Figure 2 — 2×2 multi-view panel
# ---------------------------------------------------------------------------

def plot_multiview(coords: np.ndarray, ci: dict, save_path: Path) -> None:
    fig = plt.figure(figsize=(14, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.05, wspace=0.0)

    for idx, ((elev, azim), label) in enumerate(
        zip(CFG.view_angles, CFG.view_labels)
    ):
        ax = fig.add_subplot(gs[idx // 2, idx % 2], projection="3d")
        _scatter3(ax, coords, ci)
        _style_ax3d(ax, elev, azim)
        ax.set_title(label, fontweight="bold", fontsize=11, pad=8)
        if idx == 0:
            ax.legend(
                handles=build_legend(ci), loc="upper left",
                frameon=True, framealpha=0.92, edgecolor="#cccccc",
                fancybox=False, fontsize=8,
            )

    fig.suptitle(
        "DNA Encoder Latent Space — t-SNE 3D (Four Viewing Angles)",
        fontweight="bold", fontsize=14, y=1.01,
    )
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


# ---------------------------------------------------------------------------
# Figure 3 — Thrombin Kd coloured (same angle as main)
# ---------------------------------------------------------------------------

def plot_kd(coords: np.ndarray, df: pd.DataFrame, ci: dict, save_path: Path) -> None:
    fig = plt.figure(figsize=(8.5, 7))
    ax = fig.add_subplot(111, projection="3d")
    _style_ax3d(ax, *CFG.view_angles[0])

    mask_t = ci["mask_thrombin"]
    mask_other = ~mask_t

    # Other targets: all grey circles in the Kd view.
    ax.scatter(
        coords[mask_other, 0], coords[mask_other, 1], coords[mask_other, 2],
        c="#8a8f93", s=8, alpha=0.45, marker="o", depthshade=True,
        edgecolors="none", rasterized=True, zorder=1,
    )
    # Thrombin: stars coloured by Kd. "turbo" runs cold-to-warm without a white midpoint.
    kd_vals = df.loc[mask_t, "kd_float"].values
    valid = np.isfinite(kd_vals)
    coords_t = coords[mask_t]

    if valid.any():
        log_kd = np.log10(np.clip(kd_vals[valid], 0.1, 1e5))
        sc = ax.scatter(
            coords_t[valid, 0], coords_t[valid, 1], coords_t[valid, 2],
            c=log_kd, cmap="turbo", s=90, alpha=0.97,
            marker="*", depthshade=False,
            edgecolors="#111111", linewidths=0.35, zorder=5,
            vmin=log_kd.min() - 0.2, vmax=log_kd.max() + 0.2,
        )
        cbar = fig.colorbar(sc, ax=ax, shrink=0.55, aspect=20, pad=0.02)
        cbar.set_label(r"$\log_{10}$(Kd / nM)", fontsize=10)
        cbar.ax.tick_params(labelsize=8)

    if (~valid).any():
        ax.scatter(
            coords_t[~valid, 0], coords_t[~valid, 1], coords_t[~valid, 2],
            c="#b0b0b0", edgecolors="#111111", s=90,
            marker="*", linewidths=0.35, zorder=4,
        )

    ax.legend(
        handles=[
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#1f78ff",
                   markeredgecolor="#111111", markeredgewidth=0.35,
                   markersize=11, label="Thrombin"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#8a8f93",
                   markeredgewidth=0, markersize=6, label="Other target"),
        ],
        loc="upper left", frameon=True, framealpha=0.92,
        edgecolor="#cccccc", fancybox=False, fontsize=8.5,
        bbox_to_anchor=(0.01, 0.99),
    )

    ax.set_title("DNA Encoder Latent Space (t-SNE 3D) — Thrombin Kd",
                 fontweight="bold", pad=14, fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    setup_style()
    for d in [CFG.fig_dir, CFG.table_dir, CFG.cache_dir]:
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # [1] Metadata
    print("\n[1/4] Loading metadata …")
    df = load_metadata()

    # [2] Model
    print("\n[2/4] Loading scorer …")
    model = load_scorer(device)

    # [3] Embeddings (cached)
    print("\n[3/4] Encoding sequences …")
    embs = encode(model, df["seq"].tolist(), device, tag="real")
    print(f"  Shape: {embs.shape}")

    # [4] t-SNE 3D
    print("\n[4/4] Running t-SNE 3D …")
    n = len(embs)
    perp = CFG.tsne_perplexity or min(30, max(5, n // 5))
    print(f"  perplexity={perp}  max_iter={CFG.tsne_max_iter}  n={n}")
    tsne = TSNE(
        n_components=3,
        perplexity=perp,
        random_state=CFG.seed,
        learning_rate="auto",
        init="pca",
        max_iter=CFG.tsne_max_iter,
    )
    coords = tsne.fit_transform(embs)
    print(f"  KL divergence: {tsne.kl_divergence_:.4f}")

    # Class info
    ci = build_class_info(df)
    print(f"\n  Top-1 target : {ci['top1_name']}  (n={ci['mask_top1'].sum()})")
    print(f"  Top-2 target : {ci['top2_name']}  (n={ci['mask_top2'].sum()})")
    print(f"  Thrombin     : (n={ci['mask_thrombin'].sum()})")
    print(f"  Background   : (n={ci['mask_bg'].sum()})")

    # Figures
    print("\n  Generating figures …")
    plot_main(coords, ci, CFG.fig_dir / "dna_tsne3d_main.png")
    plot_multiview(coords, ci, CFG.fig_dir / "dna_tsne3d_multiview.png")
    plot_kd(coords, df, ci, CFG.fig_dir / "dna_tsne3d_kd.png")

    # Embedding table
    pd.DataFrame({
        "sample_id":   df["sample_id"],
        "target_name": df["target_clean"],
        "is_thrombin": df["is_thrombin"],
        "sequence":    df["seq"],
        "kd_nm":       df["kd_float"],
        "tsne3d_1":    coords[:, 0],
        "tsne3d_2":    coords[:, 1],
        "tsne3d_3":    coords[:, 2],
    }).to_csv(CFG.table_dir / "dna_tsne3d_embeddings.csv", index=False)
    print(f"  Saved: dna_tsne3d_embeddings.csv")

    summary = {
        "n_samples":       len(df),
        "n_thrombin":      int(ci["mask_thrombin"].sum()),
        "top1_target":     ci["top1_name"],
        "top2_target":     ci["top2_name"],
        "n_top1":          int(ci["mask_top1"].sum()),
        "n_top2":          int(ci["mask_top2"].sum()),
        "n_background":    int(ci["mask_bg"].sum()),
        "tsne_kl_div":     round(float(tsne.kl_divergence_), 4),
        "tsne_perplexity": int(perp),
        "embedding_dim":   int(embs.shape[1]),
        "figures": [
            "dna_tsne3d_main.png       — single best-angle (paper / PPT)",
            "dna_tsne3d_multiview.png  — 2x2 four viewing angles",
            "dna_tsne3d_kd.png         — Thrombin Kd gradient",
        ],
    }
    (CFG.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{'='*55}")
    print(json.dumps(summary, indent=2))
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
