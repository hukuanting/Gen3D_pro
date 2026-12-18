"""
Task 09 — Residue Ablation Impact
=================================
Causal intervention experiment: mask individual protein residues and observe
changes in DNA token probability during teacher-forced inference.

This identifies exactly which protein residues are causally responsible for
selecting specific DNA bases in the aptamer.

Outputs
-------
- residue_ablation_panel.png   : Publication-quality 2-panel figure
- residue_ablation_metrics.json : Full statistical results
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[4]  # project root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.modeling.data.generator_data import (
    encode_generator_sequence,
    seq_len_to_bin,
)
from scripts.data_prep import build_finetune_feature_dataset as bffd
from scripts.modeling.inference.design_pipeline import _build_site_graphs
from scripts.modeling.inference.generator_inference import AptamerGenerator
from scripts.modeling.inference.predictor import AptamerPredictor

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
TASK_DIR = Path(__file__).resolve().parent
OUT_DIR = TASK_DIR

SCORER_CKPT = ROOT / "05_model_output/checkpoints" / "finetune_all_official_v6" / "best.pt"
GENERATOR_CKPT = ROOT / "05_model_output/checkpoints" / "generator_dpo_official_v4" / "best.pt"
COMPLEX_PATH = ROOT / "07_validation/xai_reports" / "explainable" / "hd22_ans.cif"
PURE_PATH = ROOT / "07_validation/xai_reports" / "explainable" / "thrombin.cif"
SEQUENCE_PATH = ROOT / "07_validation/xai_reports" / "explainable" / "model_S2_1.txt"

BASE_TOKENS = {"A": 1, "C": 2, "G": 3, "T": 4}
BASE_NAMES = ["A", "C", "G", "T"]
BASE_IDS = [1, 2, 3, 4]


# ===================================================================
# Helper: get site embedding from scorer protein tower
# ===================================================================
def _site_embedding(predictor, generator, site_graph):
    """Encode site graph → (site_emb [1,N,H], site_mask [1,N])."""
    p_batch = predictor._prepare_protein(site_graph)
    use_multi = getattr(generator.cfg.generator, "use_multi_token_site", True)
    if use_multi and hasattr(predictor.model.protein_tower, "encode_dense"):
        max_nodes = int(getattr(generator.cfg.generator, "site_max_nodes", 128))
        return predictor.model.protein_tower.encode_dense(
            x_lock=p_batch["x_lock"],
            x_esm=p_batch["x_esm"],
            pos=p_batch["pos"],
            edge_index=p_batch["edge_index"],
            edge_attr=p_batch["edge_attr"],
            batch=p_batch["batch"],
            max_nodes=max_nodes,
        )
    return predictor.model.encode_protein(p_batch), None


# ===================================================================
# Helper: teacher-forced token probabilities
# ===================================================================
def _teacher_forced_probs(generator, site_emb, site_mask, sequence):
    """Run teacher-forced forward; return [L, vocab] softmax probabilities."""
    tokens = encode_generator_sequence(sequence, add_bos=True, add_eos=True)
    input_tokens = torch.tensor(
        tokens[:-1], dtype=torch.long, device=generator.device
    ).unsqueeze(0)
    length_bin = torch.tensor(
        [seq_len_to_bin(len(sequence))], dtype=torch.long, device=generator.device
    )

    with torch.no_grad():
        logits = generator.model(
            input_tokens,
            site_emb=site_emb,
            site_mask=site_mask,
            length_bin=length_bin,
        )
    # logits: [1, T, V]
    probs = F.softmax(logits[0, :, :], dim=-1).cpu().numpy()  # [T, V]
    return probs[: len(sequence), :]


# ===================================================================
# Main
# ===================================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Task09] Device: {device}")

    # Read known aptamer sequence
    sequence = "".join(
        ch for ch in SEQUENCE_PATH.read_text(encoding="utf-8").strip().upper()
        if ch in "ACGT"
    )
    print(f"[Task09] Known sequence ({len(sequence)} nt): {sequence[:40]}...")

    # ------------------------------------------------------------------
    # 1. Load models
    # ------------------------------------------------------------------
    print("[Task09] Loading scorer...")
    predictor = AptamerPredictor(SCORER_CKPT, device=device)
    print("[Task09] Loading generator...")
    generator = AptamerGenerator(GENERATOR_CKPT, scorer_checkpoint_path=None, device=device)

    # ------------------------------------------------------------------
    # 2. Build site graphs and reconstruct node keys
    # ------------------------------------------------------------------
    print("[Task09] Preparing protein context & building site graphs...")
    # Get ctx to reconstruct the exact node_keys list
    ctx = bffd._prepare_protein_context(
        pure_path=PURE_PATH,
        pure_protein_id=str(PURE_PATH.stem),
        esm_encoder=None,
        esm2_target_dim=64,
        seed=42,
        runtime_root=OUT_DIR / "runtime",
        apbs_exe=str(ROOT / "third_party/APBS-3.0.0_Windows" / "bin" / "apbs.exe"),
        strict_physics=False,
    )

    sites = _build_site_graphs(
        complex_path=COMPLEX_PATH,
        pure_path=PURE_PATH,
        runtime_root=OUT_DIR / "runtime",
        esm_backend="none",
        esm_model_name="esm2_t30_150M_UR50D",
        esm_device="cpu",
        esm2_target_dim=64,
        strict_physics=False,
        apbs_exe=str(ROOT / "third_party/APBS-3.0.0_Windows" / "bin" / "apbs.exe"),
        seed=42,
        residue_keys="",
    )
    if not sites:
        raise RuntimeError("No sites were built.")
    site = sites[0]
    site_id = str(site.get("site_id", "S1"))
    print(f"[Task09] Using site: {site_id}")

    # Reconstruct exact node_keys (order of nodes in graph)
    pure_keys = bffd._parse_residue_keys(site["pure_contact_residues"])
    site_keys = {k for k in pure_keys if k in ctx["lookup"] and k in ctx["all_residue_centers"]}
    
    # Same logic as in _build_graph_from_site to get node_keys
    site_centers = np.asarray([ctx["all_residue_centers"][k] for k in sorted(site_keys)], dtype=np.float32)
    center_keys = list(ctx["all_residue_centers"].keys())
    center_mat = np.asarray([ctx["all_residue_centers"][k] for k in center_keys], dtype=np.float32)
    min_d = np.sqrt(((center_mat[:, None, :] - site_centers[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    
    node_keys = []
    allowed_patch_chains = {ch for ch, _ in site_keys}
    for i, d in enumerate(min_d):
        key = center_keys[i]
        if key not in ctx["lookup"]:
            continue
        if key[0] not in allowed_patch_chains:
            continue
        if float(d) <= 8.0:
            node_keys.append(key)
    node_keys = sorted(node_keys, key=lambda x: (x[0], x[1]))

    # Create descriptive residue labels (e.g. "ARG:77")
    labels = []
    for k in node_keys:
        res = ctx["lookup"][k]
        rn = res.get_resname().strip().upper()
        labels.append(f"{rn}:{k[1]}")

    print(f"[Task09] Built {len(labels)} residue labels. First few: {labels[:10]}")

    # ------------------------------------------------------------------
    # 3. Get real site embedding
    # ------------------------------------------------------------------
    site_emb, site_mask = _site_embedding(predictor, generator, site["graph"])
    valid_n = int(site_mask[0].sum().item()) if site_mask is not None else site_emb.shape[1]
    
    # Truncate labels or node_keys to match valid_n
    labels = labels[:valid_n]
    print(f"[Task09] valid_n = {valid_n}, labels = {len(labels)}")

    # ------------------------------------------------------------------
    # 4. Run baseline teacher-forced generation
    # ------------------------------------------------------------------
    print("[Task09] Running baseline generation...")
    baseline_probs = _teacher_forced_probs(generator, site_emb, site_mask, sequence)  # [L, V]
    baseline_base_probs = baseline_probs[:, BASE_IDS]  # [L, 4]
    baseline_base_probs = baseline_base_probs / baseline_base_probs.sum(axis=1, keepdims=True).clip(1e-12)

    # ------------------------------------------------------------------
    # 5. Ablation loop
    # ------------------------------------------------------------------
    print(f"[Task09] Running ablation on {valid_n} residues...")
    # Matrices to store results: shape [L, valid_n]
    delta_p_matrix = np.zeros((len(sequence), valid_n), dtype=np.float32)
    kl_matrix = np.zeros((len(sequence), valid_n), dtype=np.float32)

    eps = 1e-10

    for r_idx in range(valid_n):
        if r_idx % 10 == 0:
            print(f"  Ablating residue {r_idx}/{valid_n} ({labels[r_idx]})...")
        
        # Clone site_emb and zero out residue r_idx
        ablated_emb = site_emb.clone()
        ablated_emb[0, r_idx, :] = 0.0

        ablated_probs = _teacher_forced_probs(generator, ablated_emb, site_mask, sequence)
        ablated_base_probs = ablated_probs[:, BASE_IDS]  # [L, 4]
        ablated_base_probs = ablated_base_probs / ablated_base_probs.sum(axis=1, keepdims=True).clip(1e-12)

        # 1. Delta P for correct base: P_baseline - P_ablated
        for pos_idx, base in enumerate(sequence):
            base_idx = BASE_NAMES.index(base)
            delta_p_matrix[pos_idx, r_idx] = float(
                baseline_base_probs[pos_idx, base_idx] - ablated_base_probs[pos_idx, base_idx]
            )

        # 2. KL divergence at each position: KL(baseline || ablated)
        kl = np.sum(
            baseline_base_probs * np.log((baseline_base_probs + eps) / (ablated_base_probs + eps)),
            axis=1,
        )
        kl_matrix[:, r_idx] = kl

    # ------------------------------------------------------------------
    # 6. Analyze top causal residue-base pairs
    # ------------------------------------------------------------------
    # We look for pairs (residue, DNA position) with the largest positive Delta P
    # Positive Delta P means ablation decreased correct base probability (causal support)
    flat_indices = np.argsort(delta_p_matrix.ravel())[::-1]
    top_pairs = []
    for idx in flat_indices[:20]:
        pos_idx, r_idx = np.unravel_index(idx, delta_p_matrix.shape)
        val = float(delta_p_matrix[pos_idx, r_idx])
        if val > 0.001:
            top_pairs.append({
                "dna_position": int(pos_idx + 1),
                "dna_base": sequence[pos_idx],
                "residue_index": int(r_idx),
                "residue_label": labels[r_idx],
                "delta_p": val,
                "kl_divergence": float(kl_matrix[pos_idx, r_idx]),
            })

    # Save metrics
    metrics = {
        "site_id": site_id,
        "device": device,
        "sequence": sequence,
        "residues": labels,
        "top_causal_pairs": top_pairs,
        "mean_delta_p": float(np.mean(delta_p_matrix)),
        "max_delta_p": float(np.max(delta_p_matrix)),
        "mean_kl": float(np.mean(kl_matrix)),
        "max_kl": float(np.max(kl_matrix)),
    }
    (OUT_DIR / "residue_ablation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 7. Generate publication-quality figure
    # ------------------------------------------------------------------
    print("[Task09] Plotting residue ablation panel...")
    _plot_panel(delta_p_matrix, labels, sequence, top_pairs, OUT_DIR / "residue_ablation_panel.png")
    print(f"[Task09] Done. Outputs in {OUT_DIR}")


# ===================================================================
# Plotting
# ===================================================================
def _plot_panel(delta_p_matrix, labels, sequence, top_pairs, output_path):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.linewidth": 0.8,
    })

    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.2, 0.8], hspace=0.35,
                           left=0.08, right=0.95, top=0.92, bottom=0.08)

    # === Panel A: Heatmap ===
    ax_a = fig.add_subplot(gs[0, 0])
    
    # We plot delta_p_matrix which shows causal support (positive values are key)
    # Clamp negative values to 0 to emphasize support (positive causal contribution)
    plot_matrix = np.clip(delta_p_matrix, a_min=0, a_max=None)
    
    im = ax_a.imshow(plot_matrix, aspect="auto", cmap="Reds", interpolation="nearest")
    
    ax_a.set_yticks(range(len(sequence)))
    ax_a.set_yticklabels([f"{i + 1}:{b}" for i, b in enumerate(sequence)], fontsize=7)
    
    ax_a.set_xticks(range(len(labels)))
    ax_a.set_xticklabels(labels, rotation=90, ha="center", fontsize=7)
    
    ax_a.set_xlabel("Ablated Protein Residue (ResName:ResSeq)", fontsize=10, fontweight="bold")
    ax_a.set_ylabel("Predicted DNA Base Position", fontsize=10, fontweight="bold")
    ax_a.set_title("(A) Causal Impact Heatmap: ΔP(correct base) upon Residue Ablation", fontsize=11, fontweight="bold")
    
    cbar = fig.colorbar(im, ax=ax_a, shrink=0.8, pad=0.015)
    cbar.set_label("Causal Support ΔP (P_baseline − P_ablated)", fontsize=9)

    # === Panel B: Top causal interactions ===
    ax_b = fig.add_subplot(gs[1, 0])
    
    # Take top 12 pairs for clean bar chart visualization
    plot_pairs = top_pairs[:12]
    pair_labels = [f"{p['residue_label']} ↔ {p['dna_position']}:{p['dna_base']}" for p in plot_pairs]
    pair_values = [p["delta_p"] for p in plot_pairs]
    
    colors = ["#D73027" if "ARG" in p["residue_label"] or "LYS" in p["residue_label"] else 
              ("#FC8D59" if "TYR" in p["residue_label"] or "TRP" in p["residue_label"] or "PHE" in p["residue_label"] or "HIS" in p["residue_label"] else "#4575B4")
              for p in plot_pairs]
    
    bars = ax_b.bar(range(len(plot_pairs)), pair_values, color=colors, edgecolor="#333", linewidth=0.5, alpha=0.85)
    
    ax_b.set_xticks(range(len(plot_pairs)))
    ax_b.set_xticklabels(pair_labels, rotation=35, ha="right", fontsize=9)
    ax_b.set_ylabel("Causal Support ΔP", fontsize=10)
    ax_b.set_title("(B) Top 12 Causal Residue-Base Pairs", fontsize=11, fontweight="bold")
    
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    
    # Legend for residue groups
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#D73027", edgecolor="#333", label="Positively Charged (Arg/Lys) - Phosphate Backbone / Electrostatic Interaction"),
        Patch(facecolor="#FC8D59", edgecolor="#333", label="Aromatic (Tyr/Phe/Trp/His) - Base Stacking / Pi Interactions"),
        Patch(facecolor="#4575B4", edgecolor="#333", label="Other Amino Acids"),
    ]
    ax_b.legend(handles=legend_elements, frameon=False, fontsize=8, loc="upper right")

    # Annotate bars with values
    for bar in bars:
        h = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width() / 2, h + 0.002, f"+{h:.3f}",
                  ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.suptitle(
        "Residue Ablation Analysis: Mapping Causal Protein-DNA Interactions at Single-Residue Resolution",
        fontsize=13, fontweight="bold", y=0.97,
    )
    
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Task09] Saved panel: {output_path}")


if __name__ == "__main__":
    main()
