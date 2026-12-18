from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import mannwhitneyu


ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.modeling.data.generator_data import encode_generator_sequence, seq_len_to_bin
from scripts.modeling.inference.design_pipeline import _build_site_graphs
from scripts.modeling.inference.generator_inference import AptamerGenerator
from scripts.modeling.inference.predictor import AptamerPredictor
from scripts.xai.generator_attn_extractor import CrossAttentionExtractor


TASK_DIR = Path(__file__).resolve().parent
OUT_DIR = TASK_DIR / "contact_aware"

SCORER_CKPT = ROOT.parents[1] / "05_model_output/checkpoints" / "finetune_all_official_v6" / "best.pt"
GENERATOR_CKPT = ROOT.parents[1] / "05_model_output/checkpoints" / "generator_dpo_official_v4" / "best.pt"
COMPLEX_PATH = ROOT / "explainable" / "hd22_ans.cif"
PURE_PATH = ROOT / "explainable" / "thrombin.cif"
AF_COMPLEX_PATH = ROOT / "explainable" / "model_S2_1.cif"
SEQUENCE_PATH = ROOT / "explainable" / "model_S2_1.txt"


def _site_embedding(predictor: AptamerPredictor, generator: AptamerGenerator, site_graph: dict):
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


def _teacher_forced_attention(
    generator: AptamerGenerator,
    site_emb: torch.Tensor,
    site_mask: torch.Tensor | None,
    sequence: str,
) -> np.ndarray:
    tokens = encode_generator_sequence(sequence, add_bos=True, add_eos=True)
    # Input positions are BOS + previous bases. Row i predicts DNA base i+1.
    input_tokens = torch.tensor(tokens[:-1], dtype=torch.long, device=generator.device).unsqueeze(0)
    length_bin = torch.tensor([seq_len_to_bin(len(sequence))], dtype=torch.long, device=generator.device)

    extractor = CrossAttentionExtractor(generator.model, module_name_fragment="cross_attn")
    with torch.no_grad():
        with extractor:
            _ = generator.model(
                input_tokens,
                site_emb=site_emb,
                site_mask=site_mask,
                length_bin=length_bin,
            )

    per_layer = []
    for attn in extractor._attn_maps:
        # [B, H, T, S] -> [T, S]
        per_layer.append(attn.float().mean(dim=(0, 1)))
    heatmap = torch.stack(per_layer, dim=0).mean(dim=0).cpu().numpy()
    return heatmap[: len(sequence), :]


def _row_normalize(x: np.ndarray) -> np.ndarray:
    sums = x.sum(axis=1, keepdims=True)
    sums[sums == 0] = 1.0
    return x / sums


def _permutation_pvalue(weights: np.ndarray, contact_mask: np.ndarray, n_perm: int = 10000) -> float:
    rng = np.random.default_rng(42)
    observed = weights[contact_mask].mean() - weights[~contact_mask].mean()
    count = 0
    for _ in range(n_perm):
        shuffled = rng.permutation(contact_mask)
        stat = weights[shuffled].mean() - weights[~shuffled].mean()
        if stat >= observed:
            count += 1
    return float((count + 1) / (n_perm + 1))


def _plot_bar(labels: list[str], weights: np.ndarray, contact_mask: np.ndarray, metrics: dict, output: Path) -> None:
    colors = np.where(contact_mask, "#E84B3C", "#8A8F93")
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 0.45), 5.6), constrained_layout=True)
    bars = ax.bar(x, weights, color=colors, edgecolor="#222222", linewidth=np.where(contact_mask, 0.8, 0.25))
    for idx, (bar, is_contact) in enumerate(zip(bars, contact_mask)):
        if is_contact:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(weights.max() * 0.025, 1e-4),
                "Contact",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
                color="#B71C1C",
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Mean Cross-Attention Weight")
    ax.set_xlabel("Protein Site Residues / Nodes")
    ax.set_title("Generator Attention Enrichment on Contact Residues", fontweight="bold")
    subtitle = (
        f"Contact mean={metrics['contact_mean']:.4f}, "
        f"non-contact mean={metrics['non_contact_mean']:.4f}, "
        f"enrichment={metrics['enrichment_ratio']:.2f}x, "
        f"perm. p={metrics['permutation_p_value']:.4f}"
    )
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, va="bottom")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    contact_patch = plt.Rectangle((0, 0), 1, 1, color="#E84B3C", label="Contact residue")
    non_patch = plt.Rectangle((0, 0), 1, 1, color="#8A8F93", label="Non-contact residue")
    ax.legend(handles=[contact_patch, non_patch], frameon=False, loc="upper right")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_heatmap(heatmap: np.ndarray, sequence: str, labels: list[str], contact_mask: np.ndarray, output: Path) -> None:
    norm = _row_normalize(heatmap)
    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.42), max(7, len(sequence) * 0.18)), constrained_layout=True)
    im = ax.imshow(norm, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(len(sequence)))
    ax.set_yticklabels([f"{i + 1}:{b}" for i, b in enumerate(sequence)], fontsize=7)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([f"{lab}{'*' if contact_mask[i] else ''}" for i, lab in enumerate(labels)], rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("Protein site residue/node (* = contact)")
    ax.set_ylabel("Predicted DNA base position")
    ax.set_title("Teacher-Forced Cross-Attention Heatmap", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.015)
    cbar.set_label("Row-normalized attention")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _analyze_site(
    predictor: AptamerPredictor,
    generator: AptamerGenerator,
    site: dict,
    site_index: int,
    sequence: str,
    device: str,
) -> dict:
    graph = site["graph"]
    site_emb, site_mask = _site_embedding(predictor, generator, graph)
    valid_n = int(site_mask[0].sum().item()) if site_mask is not None else int(graph.get("x_lock", graph.get("x")).shape[0])
    labels = [f"R{i + 1}" for i in range(valid_n)]

    site_id = str(site.get("site_id", site.get("graph_meta", {}).get("site_id", f"S{site_index + 1}")))
    site_dir = OUT_DIR / site_id
    site_dir.mkdir(parents=True, exist_ok=True)

    contact_mask = graph["node_contact_mask"].detach().cpu().numpy().astype(bool)[:valid_n]
    heatmap = _teacher_forced_attention(generator, site_emb, site_mask, sequence)[:, :valid_n]
    norm = _row_normalize(heatmap)
    weights = norm.mean(axis=0)

    if contact_mask.any() and (~contact_mask).any():
        contact_mean = float(weights[contact_mask].mean())
        non_contact_mean = float(weights[~contact_mask].mean())
        enrichment = float(contact_mean / max(non_contact_mean, 1e-12))
        u_p = float(mannwhitneyu(weights[contact_mask], weights[~contact_mask], alternative="greater").pvalue)
        perm_p = _permutation_pvalue(weights, contact_mask)
    else:
        contact_mean = float("nan")
        non_contact_mean = float("nan")
        enrichment = float("nan")
        u_p = float("nan")
        perm_p = float("nan")

    top_k = min(5, len(weights))
    top_idx = np.argsort(weights)[::-1][:top_k]
    metrics = {
        "device": device,
        "sequence": sequence,
        "sequence_length": len(sequence),
        "complex_contact_source": str(COMPLEX_PATH.relative_to(ROOT)),
        "af_complex_reference": str(AF_COMPLEX_PATH.relative_to(ROOT)),
        "pure_protein_source": str(PURE_PATH.relative_to(ROOT)),
        "site_index": site_index,
        "site_id": site_id,
        "n_site_nodes": int(valid_n),
        "n_contact_nodes": int(contact_mask.sum()),
        "contact_mean": contact_mean,
        "non_contact_mean": non_contact_mean,
        "enrichment_ratio": enrichment,
        "mannwhitney_greater_p_value": u_p,
        "permutation_p_value": perm_p,
        "top_attention_nodes": [
            {"rank": rank + 1, "label": labels[i], "is_contact": bool(contact_mask[i]), "mean_attention": float(weights[i])}
            for rank, i in enumerate(top_idx)
        ],
    }

    _plot_bar(labels, weights, contact_mask, metrics, site_dir / "contact_aware_cross_attention_bar.png")
    _plot_heatmap(heatmap, sequence, labels, contact_mask, site_dir / "contact_aware_cross_attention_heatmap.png")

    np.save(site_dir / "teacher_forced_attention_heatmap.npy", heatmap)
    table = "\n".join(
        ["label,is_contact,mean_attention"]
        + [f"{label},{int(mask)},{weight:.8f}" for label, mask, weight in zip(labels, contact_mask, weights)]
    )
    (site_dir / "contact_aware_attention_weights.csv").write_text(table + "\n", encoding="utf-8")
    (site_dir / "contact_aware_attention_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def _plot_all_site_summary(metrics: list[dict], output: Path) -> None:
    labels = [m["site_id"] for m in metrics]
    enrich = [m["enrichment_ratio"] for m in metrics]
    contact_means = [m["contact_mean"] for m in metrics]
    non_means = [m["non_contact_mean"] for m in metrics]
    x = np.arange(len(metrics))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    axes[0].bar(x, enrich, color="#E84B3C", edgecolor="#222222", linewidth=0.5)
    axes[0].axhline(1.0, color="#222222", linestyle="--", linewidth=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Contact / Non-contact Mean Attention")
    axes[0].set_title("Contact Attention Enrichment", fontweight="bold")

    width = 0.36
    axes[1].bar(x - width / 2, contact_means, width=width, label="Contact", color="#E84B3C")
    axes[1].bar(x + width / 2, non_means, width=width, label="Non-contact", color="#8A8F93")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Mean Cross-Attention Weight")
    axes[1].set_title("Contact vs Non-contact Attention", fontweight="bold")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("All HD22 Sites: Contact-Aware Generator Attention", fontweight="bold")
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sequence = "".join(ch for ch in SEQUENCE_PATH.read_text(encoding="utf-8").strip().upper() if ch in "ACGT")

    predictor = AptamerPredictor(SCORER_CKPT, device=device)
    generator = AptamerGenerator(GENERATOR_CKPT, scorer_checkpoint_path=None, device=device)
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
        raise RuntimeError("No sites were built for contact-aware attention.")

    all_metrics = [
        _analyze_site(predictor, generator, site, site_index, sequence, device)
        for site_index, site in enumerate(sites)
    ]
    _plot_all_site_summary(all_metrics, OUT_DIR / "all_sites_contact_attention_summary.png")
    (OUT_DIR / "all_sites_contact_attention_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    rows = [
        "site_id,site_index,n_site_nodes,n_contact_nodes,contact_mean,non_contact_mean,enrichment_ratio,mannwhitney_greater_p_value,permutation_p_value"
    ]
    for m in all_metrics:
        rows.append(
            f"{m['site_id']},{m['site_index']},{m['n_site_nodes']},{m['n_contact_nodes']},"
            f"{m['contact_mean']:.8f},{m['non_contact_mean']:.8f},{m['enrichment_ratio']:.8f},"
            f"{m['mannwhitney_greater_p_value']:.8f},{m['permutation_p_value']:.8f}"
        )
    (OUT_DIR / "all_sites_contact_attention_summary.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(json.dumps(all_metrics, indent=2))


if __name__ == "__main__":
    main()
