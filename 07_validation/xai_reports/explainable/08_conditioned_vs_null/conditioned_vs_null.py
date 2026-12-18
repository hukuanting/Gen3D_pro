"""
Task 08 — Conditioned vs Null-Site Generation
==============================================
Causal intervention experiment: compare sequences generated with real
protein site_emb versus a zero (null) embedding.

If conditioned and null generations differ systematically, then protein
surface information **causally drives** DNA sequence design.

Outputs
-------
- conditioned_vs_null_panel.png   : Publication-quality 4-panel figure
- conditioned_vs_null_metrics.json : Full statistical results
- conditioned_sequences.txt        : Generated conditioned sequences
- null_sequences.txt               : Generated null sequences
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import chi2_contingency, mannwhitneyu

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[4]  # project root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.modeling.data.generator_data import (
    encode_generator_sequence,
    decode_generator_tokens,
    seq_len_to_bin,
    GENERATOR_VOCAB,
)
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

N_GENERATE = 200  # sequences per condition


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
    # logits: [1, T, V] — positions correspond to predictions for next token
    # We want probabilities for DNA base positions (skip BOS prediction)
    probs = F.softmax(logits[0, :, :], dim=-1).cpu().numpy()  # [T, V]
    # Position 0 predicts first base, etc.
    return probs[: len(sequence), :]


# ===================================================================
# Analysis: base frequency comparison
# ===================================================================
def _base_frequency(sequences):
    """Count base frequencies across all sequences."""
    total = Counter()
    for seq in sequences:
        for ch in seq:
            if ch in BASE_TOKENS:
                total[ch] += 1
    grand = sum(total.values())
    if grand == 0:
        return {b: 0.0 for b in BASE_NAMES}, total
    return {b: total[b] / grand for b in BASE_NAMES}, total


# ===================================================================
# Main
# ===================================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Task08] Device: {device}")

    # Read known aptamer sequence
    sequence = "".join(
        ch for ch in SEQUENCE_PATH.read_text(encoding="utf-8").strip().upper()
        if ch in "ACGT"
    )
    print(f"[Task08] Known sequence ({len(sequence)} nt): {sequence[:40]}...")

    # ------------------------------------------------------------------
    # 1. Load models
    # ------------------------------------------------------------------
    print("[Task08] Loading scorer...")
    predictor = AptamerPredictor(SCORER_CKPT, device=device)
    print("[Task08] Loading generator...")
    generator = AptamerGenerator(GENERATOR_CKPT, scorer_checkpoint_path=None, device=device)

    # ------------------------------------------------------------------
    # 2. Build site graphs
    # ------------------------------------------------------------------
    print("[Task08] Building site graphs...")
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
    print(f"[Task08] Using site: {site_id}")

    # ------------------------------------------------------------------
    # 3. Get real site embedding
    # ------------------------------------------------------------------
    print("[Task08] Encoding site embedding...")
    site_emb, site_mask = _site_embedding(predictor, generator, site["graph"])
    print(f"[Task08] site_emb shape: {site_emb.shape}")

    # ------------------------------------------------------------------
    # 4. Generate sequences: conditioned vs null
    # ------------------------------------------------------------------
    print(f"[Task08] Generating {N_GENERATE} conditioned sequences...")
    cond_seqs = generator.generate_diverse(
        site_emb=site_emb,
        num_candidates=N_GENERATE,
        site_mask=site_mask,
    )
    print(f"[Task08] Got {len(cond_seqs)} unique conditioned sequences")

    null_emb = torch.zeros_like(site_emb)
    print(f"[Task08] Generating {N_GENERATE} null sequences...")
    null_seqs = generator.generate_diverse(
        site_emb=null_emb,
        num_candidates=N_GENERATE,
        site_mask=site_mask,
    )
    print(f"[Task08] Got {len(null_seqs)} unique null sequences")

    # Save sequences
    (OUT_DIR / "conditioned_sequences.txt").write_text(
        "\n".join(cond_seqs), encoding="utf-8"
    )
    (OUT_DIR / "null_sequences.txt").write_text(
        "\n".join(null_seqs), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 5. Analysis A: Base frequency comparison
    # ------------------------------------------------------------------
    cond_freq, cond_counts = _base_frequency(cond_seqs)
    null_freq, null_counts = _base_frequency(null_seqs)

    # Chi-squared test on contingency table
    contingency = np.array(
        [[cond_counts[b] for b in BASE_NAMES], [null_counts[b] for b in BASE_NAMES]]
    )
    chi2, chi2_p, _, _ = chi2_contingency(contingency)

    print(f"[Task08] Conditioned freq: {cond_freq}")
    print(f"[Task08] Null freq:        {null_freq}")
    print(f"[Task08] Chi-squared: {chi2:.2f}, p = {chi2_p:.2e}")

    # ------------------------------------------------------------------
    # 6. Analysis B/C: Per-position token probability & KL divergence
    # ------------------------------------------------------------------
    print("[Task08] Computing teacher-forced probabilities...")
    cond_probs = _teacher_forced_probs(generator, site_emb, site_mask, sequence)
    null_probs = _teacher_forced_probs(generator, null_emb, site_mask, sequence)

    # Extract base-only probabilities [L, 4]
    cond_base_probs = cond_probs[:, BASE_IDS]  # [L, 4]
    null_base_probs = null_probs[:, BASE_IDS]  # [L, 4]

    # Normalize to sum to 1 over bases
    cond_base_probs = cond_base_probs / cond_base_probs.sum(axis=1, keepdims=True).clip(1e-12)
    null_base_probs = null_base_probs / null_base_probs.sum(axis=1, keepdims=True).clip(1e-12)

    # KL divergence per position: KL(cond || null)
    eps = 1e-10
    kl_per_pos = np.sum(
        cond_base_probs * np.log((cond_base_probs + eps) / (null_base_probs + eps)),
        axis=1,
    )

    # Probability shift for the correct base at each position
    prob_shift = []
    for i, base in enumerate(sequence):
        if base in BASE_TOKENS:
            base_idx_local = BASE_NAMES.index(base)
            delta = float(cond_base_probs[i, base_idx_local] - null_base_probs[i, base_idx_local])
            prob_shift.append(delta)
        else:
            prob_shift.append(0.0)
    prob_shift = np.array(prob_shift)

    # ------------------------------------------------------------------
    # 7. Analysis D: Scorer compatibility scores
    # ------------------------------------------------------------------
    print("[Task08] Scoring conditioned sequences...")
    cond_results = predictor.predict(site["graph"], cond_seqs[:100])
    cond_scores = [r["compatibility_score"] for r in cond_results]

    print("[Task08] Scoring null sequences...")
    null_results = predictor.predict(site["graph"], null_seqs[:100])
    null_scores = [r["compatibility_score"] for r in null_results]

    if cond_scores and null_scores:
        score_u, score_p = mannwhitneyu(cond_scores, null_scores, alternative="greater")
    else:
        score_u, score_p = 0.0, 1.0

    cond_score_mean = float(np.mean(cond_scores)) if cond_scores else 0.0
    null_score_mean = float(np.mean(null_scores)) if null_scores else 0.0

    print(f"[Task08] Scorer: cond mean={cond_score_mean:.4f}, null mean={null_score_mean:.4f}, p={score_p:.2e}")

    # ------------------------------------------------------------------
    # 8. Save metrics
    # ------------------------------------------------------------------
    metrics = {
        "site_id": site_id,
        "device": device,
        "known_sequence": sequence,
        "n_conditioned_generated": len(cond_seqs),
        "n_null_generated": len(null_seqs),
        "conditioned_base_freq": cond_freq,
        "null_base_freq": null_freq,
        "base_freq_chi2": float(chi2),
        "base_freq_chi2_p": float(chi2_p),
        "mean_kl_divergence": float(np.mean(kl_per_pos)),
        "max_kl_divergence": float(np.max(kl_per_pos)),
        "kl_per_position": [float(x) for x in kl_per_pos],
        "prob_shift_per_position": [float(x) for x in prob_shift],
        "conditioned_scorer_mean": cond_score_mean,
        "null_scorer_mean": null_score_mean,
        "scorer_mannwhitney_p": float(score_p),
        "conditioned_seq_lengths": [len(s) for s in cond_seqs],
        "null_seq_lengths": [len(s) for s in null_seqs],
    }
    (OUT_DIR / "conditioned_vs_null_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 9. Publication-quality 4-panel figure
    # ------------------------------------------------------------------
    print("[Task08] Generating publication figure...")
    _plot_panel(
        cond_freq, null_freq, chi2_p,
        cond_base_probs, null_base_probs,
        kl_per_pos,
        cond_scores, null_scores, score_p,
        sequence, prob_shift,
        OUT_DIR / "conditioned_vs_null_panel.png",
    )
    print(f"[Task08] Done. Outputs in {OUT_DIR}")


# ===================================================================
# Publication figure
# ===================================================================
def _plot_panel(
    cond_freq, null_freq, chi2_p,
    cond_base_probs, null_base_probs,
    kl_per_pos,
    cond_scores, null_scores, score_p,
    sequence, prob_shift,
    output_path,
):
    # Style
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    COND_COLOR = "#2166AC"  # blue
    NULL_COLOR = "#B2182B"  # red
    KL_COLOR = "#4DAF4A"    # green
    SHIFT_POS_COLOR = "#2166AC"
    SHIFT_NEG_COLOR = "#B2182B"

    fig = plt.figure(figsize=(14, 10), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.30,
                           left=0.08, right=0.96, top=0.92, bottom=0.08)

    # === Panel A: Base frequency comparison ===
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(4)
    width = 0.35
    bars_cond = ax_a.bar(x - width / 2, [cond_freq[b] for b in BASE_NAMES],
                         width, label="Conditioned", color=COND_COLOR,
                         edgecolor="#333", linewidth=0.5, alpha=0.9)
    bars_null = ax_a.bar(x + width / 2, [null_freq[b] for b in BASE_NAMES],
                         width, label="Null (zero emb)", color=NULL_COLOR,
                         edgecolor="#333", linewidth=0.5, alpha=0.9)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(BASE_NAMES, fontsize=12, fontweight="bold")
    ax_a.set_ylabel("Frequency", fontsize=11)
    ax_a.set_title("(A) Base Composition: Conditioned vs Null", fontsize=11, fontweight="bold")
    ax_a.legend(frameon=False, fontsize=9)

    # Annotate bars with percentage
    for bar_group in [bars_cond, bars_null]:
        for bar in bar_group:
            h = bar.get_height()
            ax_a.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                      f"{h:.1%}", ha="center", va="bottom", fontsize=7.5)

    sig_label = f"χ² p = {chi2_p:.2e}" if chi2_p < 0.001 else f"χ² p = {chi2_p:.4f}"
    sig_star = "***" if chi2_p < 0.001 else ("**" if chi2_p < 0.01 else ("*" if chi2_p < 0.05 else "n.s."))
    ax_a.text(0.98, 0.95, f"{sig_label} {sig_star}", transform=ax_a.transAxes,
              ha="right", va="top", fontsize=9, fontstyle="italic",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    # === Panel B: Per-position KL divergence ===
    ax_b = fig.add_subplot(gs[0, 1])
    positions = np.arange(len(kl_per_pos))
    ax_b.bar(positions, kl_per_pos, color=KL_COLOR, edgecolor="#333", linewidth=0.3, alpha=0.85)
    ax_b.set_xlabel("DNA Position", fontsize=10)
    ax_b.set_ylabel("KL Divergence (bits)", fontsize=10)
    ax_b.set_title("(B) Positional KL Divergence: Cond. ‖ Null", fontsize=11, fontweight="bold")

    # Mark top-5 positions
    top5_idx = np.argsort(kl_per_pos)[::-1][:5]
    for idx in top5_idx:
        ax_b.annotate(
            f"{idx + 1}:{sequence[idx]}",
            xy=(idx, kl_per_pos[idx]),
            xytext=(0, 8), textcoords="offset points",
            ha="center", fontsize=7, fontweight="bold", color="#333",
        )
    ax_b.axhline(np.mean(kl_per_pos), color="#666", linestyle="--", linewidth=0.8, alpha=0.6)
    ax_b.text(len(kl_per_pos) * 0.02, np.mean(kl_per_pos) * 1.1,
              f"mean = {np.mean(kl_per_pos):.4f}", fontsize=8, color="#666")

    # === Panel C: Probability shift for correct base ===
    ax_c = fig.add_subplot(gs[1, 0])
    colors_shift = [SHIFT_POS_COLOR if v >= 0 else SHIFT_NEG_COLOR for v in prob_shift]
    ax_c.bar(positions, prob_shift, color=colors_shift, edgecolor="#444", linewidth=0.3, alpha=0.85)
    ax_c.axhline(0, color="#333", linewidth=0.8)
    ax_c.set_xlabel("DNA Position", fontsize=10)
    ax_c.set_ylabel("ΔP(correct base)", fontsize=10)
    ax_c.set_title("(C) Probability Shift for Correct Base (Cond. − Null)", fontsize=11, fontweight="bold")

    # Annotate top shifts
    abs_shift = np.abs(prob_shift)
    top3_shift = np.argsort(abs_shift)[::-1][:5]
    for idx in top3_shift:
        if abs_shift[idx] > 0.01:
            ax_c.annotate(
                f"{idx + 1}:{sequence[idx]}\n({prob_shift[idx]:+.2f})",
                xy=(idx, prob_shift[idx]),
                xytext=(0, 10 if prob_shift[idx] >= 0 else -14),
                textcoords="offset points",
                ha="center", fontsize=6.5, fontweight="bold",
            )

    # Count positive vs negative shifts
    n_pos = int(np.sum(prob_shift > 0))
    n_neg = int(np.sum(prob_shift < 0))
    ax_c.text(0.98, 0.95, f"↑ {n_pos} positions  ↓ {n_neg} positions",
              transform=ax_c.transAxes, ha="right", va="top", fontsize=8,
              bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    # === Panel D: Scorer score distributions ===
    ax_d = fig.add_subplot(gs[1, 1])
    bins = np.linspace(
        min(min(cond_scores, default=0), min(null_scores, default=0)) - 0.5,
        max(max(cond_scores, default=0), max(null_scores, default=0)) + 0.5,
        30,
    )
    ax_d.hist(cond_scores, bins=bins, alpha=0.7, color=COND_COLOR, label="Conditioned", edgecolor="#333", linewidth=0.3)
    ax_d.hist(null_scores, bins=bins, alpha=0.7, color=NULL_COLOR, label="Null", edgecolor="#333", linewidth=0.3)
    ax_d.axvline(np.mean(cond_scores) if cond_scores else 0, color=COND_COLOR, linestyle="--", linewidth=1.5, alpha=0.8)
    ax_d.axvline(np.mean(null_scores) if null_scores else 0, color=NULL_COLOR, linestyle="--", linewidth=1.5, alpha=0.8)
    ax_d.set_xlabel("Compatibility Score", fontsize=10)
    ax_d.set_ylabel("Count", fontsize=10)
    ax_d.set_title("(D) Scorer Compatibility: Conditioned vs Null", fontsize=11, fontweight="bold")
    ax_d.legend(frameon=False, fontsize=9)

    cond_mean = np.mean(cond_scores) if cond_scores else 0
    null_mean = np.mean(null_scores) if null_scores else 0
    score_sig = "***" if score_p < 0.001 else ("**" if score_p < 0.01 else ("*" if score_p < 0.05 else "n.s."))
    ax_d.text(
        0.98, 0.95,
        f"Cond. μ = {cond_mean:.3f}\nNull μ = {null_mean:.3f}\nMW p = {score_p:.2e} {score_sig}",
        transform=ax_d.transAxes, ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
    )

    fig.suptitle(
        "Causal Validation: Protein Surface Embedding Drives DNA Sequence Design",
        fontsize=13, fontweight="bold", y=0.97,
    )

    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Task08] Saved panel: {output_path}")


if __name__ == "__main__":
    main()
