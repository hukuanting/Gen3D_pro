from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[4]
XAI_ROOT = PROJECT_ROOT / "07_validation/xai_reports"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.modeling.data.generator_data import GENERATOR_VOCAB, clean_dna_sequence, encode_generator_sequence, seq_len_to_bin
from scripts.modeling.inference.generator_inference import AptamerGenerator
from scripts.modeling.inference.predictor import AptamerPredictor
from scripts.xai.common import XLOCK_FEATURE_NAMES


BASES = ["A", "C", "G", "T"]
BASE_TOKEN_IDS = [GENERATOR_VOCAB[b] for b in BASES]
AA_FEATURES = XLOCK_FEATURE_NAMES[:20]
RULE_FEATURE_INDICES = {
    "charge": 20,
    "hydrophobicity": 21,
    "hbond_donor": 22,
    "hbond_acceptor": 23,
    "aromaticity": 24,
    "sasa_norm": 25,
    "surface_exposure": 26,
    "pocketness": 28,
    "density": 32,
}


@dataclass
class ResidueAblationSummary:
    sequence: str
    n_residues: int
    n_positions: int
    max_abs_probability_drop: float
    strongest_residue_label: str
    strongest_position_1based: int
    strongest_observed_base: str
    mean_abs_probability_drop: float
    interpretation: str


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )


def resolve_default_graph(target_query: str = "Thrombin") -> Path:
    kd_path = XAI_ROOT / "explainable" / "04_kd_validation" / "kd_results.csv"
    if kd_path.exists():
        df = pd.read_csv(kd_path, usecols=lambda c: c in {"target_name", "graph_path_resolved", "graph_path"})
        if target_query:
            sub = df[df.get("target_name", pd.Series(dtype=str)).astype(str).str.contains(target_query, case=False, na=False)]
            if not sub.empty:
                df = sub
        for _, row in df.iterrows():
            for key in ("graph_path_resolved", "graph_path"):
                value = str(row.get(key, "")).strip()
                if value and Path(value).exists():
                    return Path(value)
    raise FileNotFoundError("Could not resolve a default graph path. Pass --graph_path explicitly.")


def load_graph(path: str | Path | None, target_query: str) -> tuple[Path, dict]:
    graph_path = Path(path) if path else resolve_default_graph(target_query)
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph path not found: {graph_path}")
    return graph_path, torch.load(graph_path, map_location="cpu", weights_only=False)


def default_sequence() -> str:
    cases = XAI_ROOT / "explainable" / "05_e2e_behavior_validation" / "golden_cases.csv"
    if cases.exists():
        df = pd.read_csv(cases)
        sub = df[df["case_type"].astype(str).eq("known_positive")]
        if not sub.empty:
            return clean_dna_sequence(str(sub.iloc[0]["sequence"]))
    return "GGTTGGTGTGGTTGG"


def residue_labels(graph: dict, n: int) -> list[str]:
    for key in ("residue_labels", "residue_ids", "node_residue_ids", "residue_keys"):
        values = graph.get(key)
        if values is not None and len(values) > 0:
            return [str(v) for v in list(values)[:n]]
    return [f"R{i + 1}" for i in range(n)]


def site_embedding(
    predictor: AptamerPredictor,
    generator: AptamerGenerator,
    graph: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    p_batch = predictor._prepare_protein(graph)
    protein_tower = getattr(predictor.model, "protein_tower", None)
    if protein_tower is None or not hasattr(protein_tower, "encode_dense"):
        raise RuntimeError("Residue ablation requires a protein tower with encode_dense().")
    max_nodes = int(getattr(generator.cfg.generator, "site_max_nodes", 128))
    site_emb, site_mask = protein_tower.encode_dense(
        x_lock=p_batch["x_lock"],
        x_esm=p_batch["x_esm"],
        pos=p_batch["pos"],
        edge_index=p_batch["edge_index"],
        edge_attr=p_batch["edge_attr"],
        batch=p_batch["batch"],
        max_nodes=max_nodes,
    )
    if site_emb.ndim != 3:
        raise RuntimeError(f"Expected multi-token site embedding [B,N,D], got shape {tuple(site_emb.shape)}")
    return site_emb, site_mask


def sequence_tensors(sequence: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    seq = clean_dna_sequence(sequence)
    if not seq:
        raise ValueError("Sequence is empty after cleaning.")
    token_ids = encode_generator_sequence(seq, add_bos=True, add_eos=False)
    input_tokens = torch.tensor([token_ids[:-1]], dtype=torch.long, device=device)
    target_tokens = torch.tensor(token_ids[1:], dtype=torch.long, device=device)
    return input_tokens, target_tokens


@torch.no_grad()
def teacher_forced_probabilities(
    generator: AptamerGenerator,
    sequence: str,
    site_emb: torch.Tensor,
    site_mask: torch.Tensor,
    target_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    input_tokens, target_tokens = sequence_tensors(sequence, generator.device)
    length_bin = None
    if target_length > 0:
        length_bin = torch.tensor([seq_len_to_bin(target_length)], dtype=torch.long, device=generator.device)
    logits = generator.model(
        input_tokens,
        site_emb=site_emb,
        site_mask=site_mask,
        length_bin=length_bin,
    )
    probs = F.softmax(logits[0], dim=-1)
    observed = probs.gather(1, target_tokens.view(-1, 1)).squeeze(1).detach().cpu().numpy()
    base_probs = probs[:, BASE_TOKEN_IDS].detach().cpu().numpy()
    return observed, base_probs


def residue_annotations(graph: dict, labels: list[str], n_residues: int) -> pd.DataFrame:
    x_lock = graph.get("x_lock", graph.get("x"))
    rows = []
    if x_lock is None:
        x = np.zeros((n_residues, 0), dtype=np.float32)
    else:
        x = x_lock.detach().cpu().float().numpy()[:n_residues]
    for i in range(n_residues):
        aa_type = "UNK"
        if x.shape[1] >= 20:
            aa_idx = int(np.nanargmax(x[i, :20]))
            aa_type = AA_FEATURES[aa_idx].replace("AA_", "")
        row = {"residue_index_0based": i, "residue_label": labels[i], "aa_type": aa_type}
        for name, idx in RULE_FEATURE_INDICES.items():
            row[name] = float(x[i, idx]) if x.shape[1] > idx else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def build_ablation_tables(
    generator: AptamerGenerator,
    graph: dict,
    sequence: str,
    site_emb: torch.Tensor,
    site_mask: torch.Tensor,
    target_length: int,
    labels: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, ResidueAblationSummary]:
    sequence = clean_dna_sequence(sequence)
    valid_n = int(site_mask[0].sum().item())
    labels = labels[:valid_n]
    baseline_obs, baseline_base = teacher_forced_probabilities(generator, sequence, site_emb, site_mask, target_length)
    rows = []
    for residue_idx in range(valid_n):
        masked = site_emb.clone()
        masked[:, residue_idx, :] = 0.0
        masked_obs, masked_base = teacher_forced_probabilities(generator, sequence, masked, site_mask, target_length)
        for pos, base in enumerate(sequence):
            prob_drop = float(baseline_obs[pos] - masked_obs[pos])
            rows.append(
                {
                    "residue_index_0based": residue_idx,
                    "residue_label": labels[residue_idx],
                    "dna_position_1based": pos + 1,
                    "observed_base": base,
                    "baseline_observed_base_probability": float(baseline_obs[pos]),
                    "masked_observed_base_probability": float(masked_obs[pos]),
                    "probability_drop": prob_drop,
                    "abs_probability_drop": abs(prob_drop),
                    "baseline_A_probability": float(baseline_base[pos, 0]),
                    "baseline_C_probability": float(baseline_base[pos, 1]),
                    "baseline_G_probability": float(baseline_base[pos, 2]),
                    "baseline_T_probability": float(baseline_base[pos, 3]),
                    "masked_A_probability": float(masked_base[pos, 0]),
                    "masked_C_probability": float(masked_base[pos, 1]),
                    "masked_G_probability": float(masked_base[pos, 2]),
                    "masked_T_probability": float(masked_base[pos, 3]),
                }
            )
    impact = pd.DataFrame(rows)
    annotations = residue_annotations(graph, labels, valid_n)
    top_pairs = impact.sort_values("abs_probability_drop", ascending=False).head(50).merge(
        annotations,
        on=["residue_index_0based", "residue_label"],
        how="left",
    )
    strongest = top_pairs.iloc[0]
    summary = ResidueAblationSummary(
        sequence=sequence,
        n_residues=valid_n,
        n_positions=len(sequence),
        max_abs_probability_drop=float(strongest["abs_probability_drop"]),
        strongest_residue_label=str(strongest["residue_label"]),
        strongest_position_1based=int(strongest["dna_position_1based"]),
        strongest_observed_base=str(strongest["observed_base"]),
        mean_abs_probability_drop=float(impact["abs_probability_drop"].mean()),
        interpretation=(
            "A positive probability_drop means masking that residue reduced the probability of the observed DNA base. "
            "Large absolute drops identify residue-position pairs where the generated token is most sensitive to the protein-site representation."
        ),
    )
    return impact, top_pairs, summary


def plot_heatmap(impact: pd.DataFrame, out_path: Path, max_residues: int) -> None:
    score = impact.groupby("residue_label")["abs_probability_drop"].max().sort_values(ascending=False)
    labels = score.head(max_residues).index.tolist()
    sub = impact[impact["residue_label"].isin(labels)].copy()
    pivot = sub.pivot_table(
        index="residue_label",
        columns="dna_position_1based",
        values="abs_probability_drop",
        aggfunc="mean",
    ).loc[labels]
    fig, ax = plt.subplots(figsize=(max(8.5, pivot.shape[1] * 0.25), max(4.8, len(labels) * 0.24)))
    vmax = float(np.nanmax(pivot.values)) if np.isfinite(pivot.values).any() else 1.0
    im = ax.imshow(pivot.values, aspect="auto", cmap="magma", vmin=0, vmax=max(vmax, 1e-6))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    step = max(1, int(math.ceil(pivot.shape[1] / 24)))
    ticks = np.arange(0, pivot.shape[1], step)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(int(pivot.columns[i])) for i in ticks])
    ax.set_xlabel("DNA position")
    ax.set_title("Residue Ablation Impact on Observed Base Probability", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("|P(base) baseline - P(base) masked|")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_top_pairs(top_pairs: pd.DataFrame, out_path: Path, top_k: int) -> None:
    data = top_pairs.head(top_k).copy()
    data["label"] = (
        data["residue_label"].astype(str)
        + " -> pos "
        + data["dna_position_1based"].astype(int).astype(str)
        + " "
        + data["observed_base"].astype(str)
    )
    data = data.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, max(4.8, top_k * 0.34)))
    colors = ["#2E86AB" if v >= 0 else "#F18F01" for v in data["probability_drop"]]
    ax.barh(data["label"], data["probability_drop"], color=colors)
    ax.axvline(0, color="#222222", linewidth=1.0)
    ax.set_xlabel("Probability drop after residue masking")
    ax.set_title("Top Residue-Position Causal Sensitivities", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_report(out_dir: Path, summary: ResidueAblationSummary) -> None:
    lines = [
        "# Residue Ablation XAI Report",
        "",
        "## Question",
        "Which protein residues causally affect the probability of each DNA base during teacher-forced generation?",
        "",
        "## Method",
        "- Encode the protein site into per-residue/node embeddings using `encode_dense()`.",
        "- Run teacher-forced generation on a fixed DNA sequence to record baseline observed-base probabilities.",
        "- For each residue, zero only that residue's embedding and re-run the teacher-forced forward pass.",
        "- Record the probability drop for every residue x DNA-position pair.",
        "",
        "## Summary",
        "| Metric | Value |",
        "|---|---:|",
        f"| Sequence length | {summary.n_positions} |",
        f"| Residues analyzed | {summary.n_residues} |",
        f"| Max absolute probability drop | {summary.max_abs_probability_drop:.4f} |",
        f"| Strongest residue | {summary.strongest_residue_label} |",
        f"| Strongest DNA position | {summary.strongest_position_1based} |",
        f"| Strongest observed base | {summary.strongest_observed_base} |",
        f"| Mean absolute probability drop | {summary.mean_abs_probability_drop:.4f} |",
        "",
        "## Figures",
        "![Residue ablation heatmap](figures/residue_ablation_heatmap.png)",
        "",
        "![Top causal pairs](figures/top_causal_pairs.png)",
        "",
        "## Interpretation",
        summary.interpretation,
        "",
        "## Outputs",
        "- `tables/residue_ablation_impact.csv`",
        "- `tables/top_causal_pairs.csv`",
        "- `summary.json`",
    ]
    (out_dir / "Task_Report.md").write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Causal XAI: residue-level generator ablation.")
    parser.add_argument("--generator_ckpt", default=str(PROJECT_ROOT / "05_model_output/checkpoints" / "generator_conditional_official_v3" / "best.pt"))
    parser.add_argument("--scorer_ckpt", default=str(PROJECT_ROOT / "05_model_output/checkpoints" / "finetune_all_official_v6" / "best.pt"))
    parser.add_argument("--graph_path", default="")
    parser.add_argument("--target_query", default="Thrombin")
    parser.add_argument("--sequence", default="")
    parser.add_argument("--target_length", type=int, default=0)
    parser.add_argument("--output_dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--max_plot_residues", type=int, default=35)
    parser.add_argument("--top_k_pairs", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    return parser


def main(args: argparse.Namespace | None = None) -> Path:
    ns = build_parser().parse_args() if args is None else args
    set_style()
    out_dir = Path(ns.output_dir)
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    device = ns.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    sequence = clean_dna_sequence(ns.sequence or default_sequence())
    target_length = int(ns.target_length or len(sequence))
    graph_path, graph = load_graph(ns.graph_path or None, ns.target_query)
    predictor = AptamerPredictor(ns.scorer_ckpt, device=device)
    generator = AptamerGenerator(ns.generator_ckpt, scorer_checkpoint_path=None, device=device)
    site_emb, site_mask = site_embedding(predictor, generator, graph)
    valid_n = int(site_mask[0].sum().item())
    labels = residue_labels(graph, valid_n)

    impact, top_pairs, summary = build_ablation_tables(
        generator=generator,
        graph=graph,
        sequence=sequence,
        site_emb=site_emb,
        site_mask=site_mask,
        target_length=target_length,
        labels=labels,
    )
    impact.to_csv(table_dir / "residue_ablation_impact.csv", index=False)
    top_pairs.to_csv(table_dir / "top_causal_pairs.csv", index=False)

    plot_heatmap(impact, fig_dir / "residue_ablation_heatmap.png", max_residues=ns.max_plot_residues)
    plot_top_pairs(top_pairs, fig_dir / "top_causal_pairs.png", top_k=ns.top_k_pairs)

    payload = asdict(summary)
    payload["graph_path"] = str(graph_path)
    payload["target_length"] = target_length
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(out_dir, summary)
    print(f"Residue ablation XAI written to {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
