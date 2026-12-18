"""
Kd Visualization — Prove Model Learns Non-Random Kd Patterns.

Outputs (under explainable/04_kd_validation/):
  figures/kd_pred_vs_actual.png    — Scatter actual vs predicted (with baselines)
  figures/kd_joint_tsne.png        — Joint embedding t-SNE colored by Kd
  figures/kd_joint_umap.png        — Joint embedding UMAP colored by Kd
  figures/kd_per_target_box.png    — Box plot of actual vs predicted Kd per target
  figures/kd_residuals.png         — Residual analysis
  tables/kd_results.csv            — Full prediction results

Baselines included:
  1. Shuffled DNA sequences
  2. Random model (uninitialized DualTower)
"""
import os
import sys
import json
import random
import hashlib
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy.stats import pearsonr, spearmanr
from sklearn.manifold import TSNE
import umap

# Add project root to path
ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.modeling.config.model_config import FinetuneRunConfig
from scripts.modeling.models.dual_tower import DualTowerModel
from scripts.modeling.utils.checkpoint import load_checkpoint, restore_models
from scripts.modeling.data.sequence_utils import encode_dna_sequence, compute_folding_features
from scripts.modeling.data.collators import _pad_tokens, _stack_varlen, _build_protein_batch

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
    
    # Kd Normalization (from training data)
    kd_mean: float = 3.136919
    kd_std: float = 1.988373
    
    seed: int = 42
    batch_size: int = 64
    
    # Plotting
    fig_dir: Path = Path(__file__).resolve().parent / "figures"
    table_dir: Path = Path(__file__).resolve().parent / "tables"
    cache_dir: Path = Path(__file__).resolve().parent / ".cache"

CFG = Config()

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def setup_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })

def invert_kd(standardized_kd):
    """Convert standardized model output back to log10(Kd)."""
    # standardized = (log1p(kd) - mean) / std
    # log1p(kd) = standardized * std + mean
    log1p_kd = standardized_kd * CFG.kd_std + CFG.kd_mean
    # kd = exp(log1p_kd) - 1
    kd_nm = np.expm1(log1p_kd)
    # log10_kd = log10(kd)
    return np.log10(np.clip(kd_nm, 1e-3, 1e6))


def invert_kd_nm(standardized_kd):
    """Convert standardized model output back to Kd in nM."""
    log1p_kd = standardized_kd * CFG.kd_std + CFG.kd_mean
    return np.clip(np.expm1(log1p_kd), 0.0, 1e6)

def shuffle_sequence(seq: str) -> str:
    l = list(seq)
    random.shuffle(l)
    return "".join(l)

# ---------------------------------------------------------------------------
# Model & Data Loading
# ---------------------------------------------------------------------------

def load_model(device: torch.device, random_init: bool = False) -> DualTowerModel:
    ckpt = load_checkpoint(CFG.scorer_ckpt, device)
    cfg = FinetuneRunConfig.from_dict(ckpt.get("config", {}))
    model = DualTowerModel(cfg.protein, cfg.dna, cfg.heads).to(device)
    
    if not random_init:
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
    return model

def load_kd_data() -> pd.DataFrame:
    df = pd.read_csv(CFG.metadata_csv)
    # Filter for samples with Kd supervision
    df = df[df["has_kd_supervision"] > 0].copy()
    df["kd_nm"] = pd.to_numeric(df["kd_nm"], errors="coerce")
    df = df[df["kd_nm"].notna()].copy()
    
    # Resolve graph paths
    def _resolve(row):
        local = CFG.graph_dir / Path(str(row["graph_path"])).name
        if local.exists(): return str(local)
        if Path(str(row["graph_path"])).exists(): return str(row["graph_path"])
        return ""
    
    df["graph_path_resolved"] = df.apply(_resolve, axis=1)
    df = df[df["graph_path_resolved"] != ""].copy()
    
    df["seq"] = df["aptamer_sequence_model"].astype(str).str.strip().str.upper()
    df = df[df["seq"].str.len() > 0].copy()
    
    print(f"Loaded {len(df)} samples with valid Kd and graph paths.")
    return df.reset_index(drop=True)

# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def get_predictions(model, df, device, shuffle_dna=False):
    results = []
    
    # Cache protein embeddings since many samples share the same graph
    protein_cache = {}
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Predicting Kd"):
        g_path = row["graph_path_resolved"]
        if g_path not in protein_cache:
            graph = torch.load(g_path, map_location=device)
            # Standard protein prep logic from predictor.py
            clean_graph = {
                "x_lock": graph.get("x_lock", graph.get("x")).float(),
                "x_esm": graph.get("x_esm", torch.zeros((0,0))),
                "pos": graph.get("pos").float(),
                "edge_index": graph.get("edge_index").long(),
                "edge_attr": graph.get("edge_attr").float(),
            }
            if clean_graph["x_esm"].ndim == 1:
                clean_graph["x_esm"] = clean_graph["x_esm"].unsqueeze(-1)
            if clean_graph["x_esm"].size(1) == 0:
                clean_graph["x_esm"] = torch.zeros((clean_graph["x_lock"].size(0), 0), dtype=torch.float32)
            
            p_batch = _build_protein_batch([clean_graph])
            p_batch = {k: v.to(device) for k, v in p_batch.items()}
            
            with torch.no_grad():
                site_emb = model.encode_protein(p_batch)
            protein_cache[g_path] = site_emb
        
        site_emb = protein_cache[g_path]
        
        seq = row["seq"]
        if shuffle_dna:
            seq = shuffle_sequence(seq)
            
        toks = encode_dna_sequence(seq)
        fold = compute_folding_features(seq)
        
        tok_t, len_t = _pad_tokens([toks])
        fold_t = _stack_varlen([fold])
        
        tok_t, len_t, fold_t = tok_t.to(device), len_t.to(device), fold_t.to(device)
        
        with torch.no_grad():
            dna_emb, _ = model.encode_dna(tok_t, len_t, fold_t)
            joint_emb = torch.cat([site_emb, dna_emb], dim=-1)
            kd_pred = model.kd_head(joint_emb).item()
            
        results.append({
            "kd_pred_raw": kd_pred,
            "joint_emb": joint_emb.cpu().numpy().flatten(),
            "dna_emb": dna_emb.cpu().numpy().flatten(),
            "site_emb": site_emb.cpu().numpy().flatten()
        })
        
    return results

# ---------------------------------------------------------------------------
# Plotting Functions
# ---------------------------------------------------------------------------

def plot_pred_vs_actual_legacy_log(df_results, baselines, save_path):
    plt.figure(figsize=(8, 7))
    
    # Plot linear Kd values in nM. A small number of weak-binding examples
    # reach tens of thousands of nM, so the displayed axis is clipped.
    actual = pd.to_numeric(df_results["kd_nm"], errors="coerce").astype(float)
    predicted = pd.Series(invert_kd_nm(df_results["kd_pred_raw"]), index=df_results.index)
    finite = actual.notna() & predicted.notna() & np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[finite]
    predicted = predicted[finite]
    
    # Main model
    r, _ = pearsonr(actual, predicted)
    rho, _ = spearmanr(actual, predicted)
    display_max = max(
        600.0,
        float(np.nanpercentile(actual, 95)),
        float(np.nanpercentile(predicted, 99)),
    )
    display_max = float(np.ceil(display_max / 100.0) * 100.0)
    clip_count = int(((actual > display_max) | (predicted > display_max)).sum())
    
    sns.scatterplot(x=actual, y=predicted, alpha=0.6, label=f"Model (r={r:.3f}, ρ={rho:.3f})")
    
    # Baselines
    for name, b_df in baselines.items():
        b_pred = invert_kd(b_df["kd_pred_raw"])
        br, _ = pearsonr(actual, b_pred)
        sns.scatterplot(x=actual, y=b_pred, alpha=0.3, marker='.', label=f"{name} (r={br:.3f})")

    # Diagonal line
    lims = [
        min(plt.xlim()[0], plt.ylim()[0]),
        max(plt.xlim()[1], plt.ylim()[1]),
    ]
    plt.plot(lims, lims, 'k--', alpha=0.75, zorder=0)
    
    plt.xlabel("Actual log10(Kd/nM)")
    plt.ylabel("Predicted log10(Kd/nM)")
    plt.title("Predicted vs Actual Binding Affinity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_pred_vs_actual(df_results, baselines, save_path):
    """Scatter actual vs predicted Kd on log10(Kd/nM) axes."""
    plt.figure(figsize=(8, 7))
    actual = np.log10(pd.to_numeric(df_results["kd_nm"], errors="coerce").astype(float))
    predicted = invert_kd(df_results["kd_pred_raw"])
    finite = pd.Series(actual).notna() & pd.Series(predicted).notna() & np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[finite]
    predicted = predicted[finite]

    r, _ = pearsonr(actual, predicted)
    rho, _ = spearmanr(actual, predicted)
    sns.scatterplot(x=actual, y=predicted, alpha=0.6, label=f"Model (r={r:.3f}, rho={rho:.3f})")

    for name, b_df in baselines.items():
        b_pred = invert_kd(b_df["kd_pred_raw"])
        b_pred = pd.Series(b_pred, index=df_results.index)[finite]
        br, _ = pearsonr(actual, b_pred)
        sns.scatterplot(x=actual, y=b_pred, alpha=0.3, marker=".", label=f"{name} (r={br:.3f})")

    lims = [
        min(plt.xlim()[0], plt.ylim()[0]),
        max(plt.xlim()[1], plt.ylim()[1]),
    ]
    plt.plot(lims, lims, "k--", alpha=0.75, zorder=0)
    plt.xlabel("Actual log10(Kd/nM)")
    plt.ylabel("Predicted log10(Kd/nM)")
    plt.title("Predicted vs Actual Binding Affinity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_dim_reduction(coords, kd_vals, title, save_path):
    plt.figure(figsize=(10, 8))
    sc = plt.scatter(coords[:, 0], coords[:, 1], c=kd_vals, cmap='RdYlGn_r', alpha=0.8, s=30)
    plt.colorbar(sc, label="Actual log10(Kd/nM)")
    plt.title(title)
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_per_target(df_results, save_path):
    top_targets = df_results["target_name"].value_counts().head(8).index
    df_sub = df_results[df_results["target_name"].isin(top_targets)].copy()
    df_sub["log10_kd_actual"] = np.log10(df_sub["kd_nm"])
    df_sub["log10_kd_pred"] = invert_kd(df_sub["kd_pred_raw"])
    
    # Melt for side-by-side boxplots
    df_melt = df_sub.melt(id_vars=["target_name"], value_vars=["log10_kd_actual", "log10_kd_pred"],
                          var_name="Type", value_name="log10_Kd")
    df_melt["Type"] = df_melt["Type"].map({"log10_kd_actual": "Actual", "log10_kd_pred": "Predicted"})
    
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df_melt, x="target_name", y="log10_Kd", hue="Type")
    plt.xticks(rotation=45, ha='right')
    plt.title("Actual vs Predicted Kd Distributions by Target")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_residuals(df_results, save_path):
    actual = np.log10(df_results["kd_nm"])
    predicted = invert_kd(df_results["kd_pred_raw"])
    residuals = predicted - actual
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Residuals vs Actual
    sns.scatterplot(x=actual, y=residuals, alpha=0.5, ax=axes[0])
    axes[0].axhline(0, color='r', linestyle='--')
    axes[0].set_xlabel("Actual log10(Kd/nM)")
    axes[0].set_ylabel("Residual (Pred - Actual)")
    axes[0].set_title("Residuals vs Actual")
    
    # Histogram of residuals
    sns.histplot(residuals, kde=True, ax=axes[1])
    axes[1].set_title("Distribution of Residuals")
    axes[1].set_xlabel("Residual (Pred - Actual)")
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    setup_style()
    for d in [CFG.fig_dir, CFG.table_dir, CFG.cache_dir]:
        d.mkdir(parents=True, exist_ok=True)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    df = load_kd_data()
    
    # 1. Main Model Predictions
    print("Loading official model...")
    model = load_model(device)
    main_results = get_predictions(model, df, device)
    df_results = df.copy()
    for k in ["kd_pred_raw", "joint_emb", "dna_emb", "site_emb"]:
        df_results[k] = [r[k] for r in main_results]
        
    # 2. Baseline: Shuffled DNA
    print("Running Shuffled DNA baseline...")
    shuffled_results = get_predictions(model, df, device, shuffle_dna=True)
    df_shuffled = pd.DataFrame(shuffled_results)
    
    # 3. Baseline: Random Model
    print("Running Random Model baseline...")
    random_model = load_model(device, random_init=True)
    random_results = get_predictions(random_model, df, device)
    df_random = pd.DataFrame(random_results)
    
    # 4. Save results
    df_results.to_csv(CFG.table_dir / "kd_results.csv", index=False)
    
    # 5. Dimensionality Reduction on Joint Embeddings
    print("Running t-SNE and UMAP on joint embeddings...")
    joint_embs = np.stack(df_results["joint_emb"].values)
    actual_log_kd = np.log10(df_results["kd_nm"]).values
    
    tsne = TSNE(n_components=2, random_state=CFG.seed)
    tsne_coords = tsne.fit_transform(joint_embs)
    plot_dim_reduction(tsne_coords, actual_log_kd, "Joint Embedding t-SNE (Colored by Actual Kd)", 
                       CFG.fig_dir / "kd_joint_tsne.png")
    
    reducer = umap.UMAP(random_state=CFG.seed)
    umap_coords = reducer.fit_transform(joint_embs)
    plot_dim_reduction(umap_coords, actual_log_kd, "Joint Embedding UMAP (Colored by Actual Kd)", 
                       CFG.fig_dir / "kd_joint_umap.png")
    
    # 6. Final Plots
    print("Generating final analysis plots...")
    baselines = {
        "Shuffled DNA": df_shuffled,
        "Random Model": df_random
    }
    plot_pred_vs_actual(df_results, baselines, CFG.fig_dir / "kd_pred_vs_actual.png")
    plot_per_target(df_results, CFG.fig_dir / "kd_per_target_box.png")
    plot_residuals(df_results, CFG.fig_dir / "kd_residuals.png")
    
    print("\nKd Visualization pipeline completed.")
    print(f"Results saved in: {CFG.out_dir}")

if __name__ == "__main__":
    main()
