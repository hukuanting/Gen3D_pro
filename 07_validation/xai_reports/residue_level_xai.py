from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore", message="enable_nested_tensor is True.*", category=UserWarning)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.modeling.data.collators import _pad_tokens, _stack_varlen
from scripts.modeling.data.sequence_utils import compute_folding_features, encode_dna_sequence
from scripts.xai.common import XLOCK_FEATURE_NAMES, graph_to_protein_dict, load_all_graph_rows, load_dual_tower


FIG_DPI = 300
AA_NAMES = [
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
]


@dataclass
class ResidueExplanationSummary:
    sequence: str
    sample_id: str
    baseline_compatibility: float
    baseline_kd_proxy: float
    top_residues: list[str]
    top_xlock_features: list[str]
    largest_occlusion_drop: float
    best_counterfactual_gain: float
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


def save_figure(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    try:
        fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    finally:
        plt.close(fig)


def load_graph(path: Path) -> dict:
    return torch.load(str(path), map_location="cpu", weights_only=False)


def clean_sequence(seq: str) -> str:
    return "".join(ch for ch in str(seq).upper().replace("U", "T") if ch in {"A", "C", "G", "T"})


def residue_labels_from_graph(graph: dict, row: pd.Series | None = None) -> list[str]:
    for key in ("residue_labels", "residue_ids", "node_residue_ids", "residue_keys"):
        values = graph.get(key)
        if values:
            return [str(v) for v in values]
    if row is not None:
        for key in ("pure_contact_residues", "complex_contact_residues"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                parts = [p.strip() for p in value.split(";") if p.strip()]
                if parts:
                    n = int(graph.get("x_lock", graph.get("x")).shape[0])
                    labels = parts[:n]
                    if len(labels) < n:
                        labels.extend([f"R{i + 1}" for i in range(len(labels), n)])
                    return labels
    n_nodes = int(graph.get("x_lock", graph.get("x")).shape[0])
    return [f"R{i + 1}" for i in range(n_nodes)]


def prepare_dna(sequence: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens, lengths = _pad_tokens([encode_dna_sequence(sequence)])
    folds = _stack_varlen([compute_folding_features(sequence)])
    return tokens.to(device), lengths.to(device), folds.to(device)


class CompatibilityGraphWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, graph: dict, sequence: str, device: torch.device):
        super().__init__()
        self.model = model
        self.graph = graph_to_protein_dict(graph)
        self.sequence = clean_sequence(sequence) or "ACGTACGTACGT"
        self.device = device
        self.tokens, self.lengths, self.fold = prepare_dna(self.sequence, device)
        self.register_buffer("pos", self.graph["pos"].to(device), persistent=False)
        self.register_buffer("edge_index", self.graph["edge_index"].to(device), persistent=False)
        self.register_buffer("edge_attr", self.graph["edge_attr"].to(device), persistent=False)
        self.register_buffer("batch", torch.zeros(self.graph["x_lock"].shape[0], dtype=torch.long, device=device), persistent=False)

    def _batch(self, x_lock: torch.Tensor, x_esm: torch.Tensor, edge_attr: torch.Tensor | None = None) -> dict:
        if x_esm.ndim == 1:
            x_esm = x_esm.unsqueeze(-1)
        if x_esm.size(1) == 0:
            x_esm = torch.zeros((x_lock.size(0), 0), dtype=x_lock.dtype, device=x_lock.device)
        return {
            "x_lock": x_lock,
            "x_esm": x_esm,
            "pos": self.pos,
            "edge_index": self.edge_index,
            "edge_attr": self.edge_attr if edge_attr is None else edge_attr,
            "batch": self.batch,
        }

    def predict_from_tensors(
        self,
        x_lock: torch.Tensor,
        x_esm: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        return_dict: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        batch = self._batch(x_lock, x_esm, edge_attr=edge_attr)
        out = self.model(batch, self.tokens, self.lengths, self.fold, return_attn=False)
        if return_dict:
            return out
        return out["compat_logits"].reshape(-1)

    def forward(self, x_lock: torch.Tensor, x_esm: torch.Tensor | None = None) -> torch.Tensor:
        if x_lock.ndim == 3:
            outputs = []
            for i in range(x_lock.size(0)):
                xi = x_lock[i]
                ei = x_esm[i] if x_esm is not None and x_esm.ndim == 3 else self.graph["x_esm"].to(x_lock.device)
                outputs.append(self.predict_from_tensors(xi, ei).reshape(1))
            return torch.cat(outputs, dim=0)
        if x_esm is None:
            x_esm = self.graph["x_esm"].to(x_lock.device)
        return self.predict_from_tensors(x_lock, x_esm)


def baseline_score(wrapper: CompatibilityGraphWrapper, x_lock: torch.Tensor, x_esm: torch.Tensor) -> tuple[float, float]:
    with torch.no_grad():
        out = wrapper.predict_from_tensors(x_lock, x_esm, return_dict=True)
    compat = float(out["compat_logits"].reshape(-1)[0].detach().cpu())
    kd = float(out["kd_pred"].reshape(-1)[0].detach().cpu())
    return compat, kd


def integrated_gradients(
    wrapper: CompatibilityGraphWrapper,
    x_lock: torch.Tensor,
    x_esm: torch.Tensor,
    steps: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    baseline_lock = torch.zeros_like(x_lock)
    baseline_esm = torch.zeros_like(x_esm)
    total_lock = torch.zeros_like(x_lock)
    total_esm = torch.zeros_like(x_esm)
    for alpha in torch.linspace(0.0, 1.0, max(1, steps), device=x_lock.device):
        cur_lock = (baseline_lock + alpha * (x_lock - baseline_lock)).detach().requires_grad_(True)
        cur_esm = (baseline_esm + alpha * (x_esm - baseline_esm)).detach().requires_grad_(True)
        score = wrapper.predict_from_tensors(cur_lock, cur_esm).sum()
        grad_lock, grad_esm = torch.autograd.grad(score, (cur_lock, cur_esm), retain_graph=False, allow_unused=True)
        if grad_lock is not None:
            total_lock = total_lock + grad_lock
        if grad_esm is not None:
            total_esm = total_esm + grad_esm
    attr_lock = (x_lock - baseline_lock) * total_lock / float(max(1, steps))
    attr_esm = (x_esm - baseline_esm) * total_esm / float(max(1, steps))
    return attr_lock.detach().cpu().numpy(), attr_esm.detach().cpu().numpy()


def saliency(wrapper: CompatibilityGraphWrapper, x_lock: torch.Tensor, x_esm: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    cur_lock = x_lock.detach().clone().requires_grad_(True)
    cur_esm = x_esm.detach().clone().requires_grad_(True)
    score = wrapper.predict_from_tensors(cur_lock, cur_esm).sum()
    grad_lock, grad_esm = torch.autograd.grad(score, (cur_lock, cur_esm), retain_graph=False, allow_unused=True)
    if grad_lock is None:
        grad_lock = torch.zeros_like(x_lock)
    if grad_esm is None:
        grad_esm = torch.zeros_like(x_esm)
    return grad_lock.detach().cpu().numpy(), grad_esm.detach().cpu().numpy()


def occlusion_scan(
    wrapper: CompatibilityGraphWrapper,
    x_lock: torch.Tensor,
    x_esm: torch.Tensor,
    baseline_compat: float,
) -> pd.DataFrame:
    rows = []
    for idx in range(x_lock.size(0)):
        mod_lock = x_lock.clone()
        mod_esm = x_esm.clone()
        mod_lock[idx] = 0.0
        if mod_esm.numel() > 0:
            mod_esm[idx] = 0.0
        compat, kd = baseline_score(wrapper, mod_lock, mod_esm)
        rows.append(
            {
                "residue_index": idx,
                "masked_compatibility": compat,
                "masked_kd_proxy": kd,
                "occlusion_delta": compat - baseline_compat,
                "occlusion_drop": baseline_compat - compat,
            }
        )
    return pd.DataFrame(rows)


def residue_swap_scan(
    wrapper: CompatibilityGraphWrapper,
    x_lock: torch.Tensor,
    x_esm: torch.Tensor,
    residue_indices: list[int],
    baseline_compat: float,
) -> pd.DataFrame:
    rows = []
    for idx in residue_indices:
        for aa_idx, aa_name in enumerate(AA_NAMES):
            mod_lock = x_lock.clone()
            mod_lock[idx, :20] = 0.0
            mod_lock[idx, aa_idx] = 1.0
            compat, kd = baseline_score(wrapper, mod_lock, x_esm)
            rows.append(
                {
                    "residue_index": idx,
                    "new_amino_acid": aa_name,
                    "counterfactual_compatibility": compat,
                    "counterfactual_kd_proxy": kd,
                    "counterfactual_delta": compat - baseline_compat,
                }
            )
    return pd.DataFrame(rows)


def try_pyg_gnn_explainer(
    wrapper: CompatibilityGraphWrapper,
    x_lock: torch.Tensor,
    x_esm: torch.Tensor,
    output_dir: Path,
    epochs: int,
) -> dict:
    try:
        from torch_geometric.explain import Explainer, GNNExplainer
    except Exception as exc:
        return {"status": "skipped", "reason": f"torch_geometric Explainer unavailable: {exc}"}

    class PyGCompatModel(torch.nn.Module):
        def __init__(self, wrapped: CompatibilityGraphWrapper, fixed_x_esm: torch.Tensor):
            super().__init__()
            self.wrapped = wrapped
            self.fixed_x_esm = fixed_x_esm

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor | None = None) -> torch.Tensor:
            old_edge_index = self.wrapped.edge_index
            self.wrapped.edge_index = edge_index
            out = self.wrapped.predict_from_tensors(x, self.fixed_x_esm, edge_attr=edge_attr)
            self.wrapped.edge_index = old_edge_index
            return torch.sigmoid(out).reshape(1)

    model = PyGCompatModel(wrapper, x_esm).to(x_lock.device).eval()

    def _run(edge_mask_type: str | None) -> dict:
        explainer = Explainer(
            model=model,
            algorithm=GNNExplainer(epochs=int(epochs)),
            explanation_type="model",
            node_mask_type="attributes",
            edge_mask_type=edge_mask_type,
            model_config={
                "mode": "binary_classification",
                "task_level": "graph",
                "return_type": "probs",
            },
        )
        explanation = explainer(
            x=x_lock,
            edge_index=wrapper.edge_index,
            edge_attr=wrapper.edge_attr,
        )
        node_mask = explanation.node_mask.detach().cpu().numpy() if explanation.node_mask is not None else None
        edge_mask = explanation.edge_mask.detach().cpu().numpy() if explanation.edge_mask is not None else None
        if node_mask is not None:
            np.save(output_dir / "gnnexplainer_node_mask.npy", node_mask)
        if edge_mask is not None:
            np.save(output_dir / "gnnexplainer_edge_mask.npy", edge_mask)
        return {
            "status": "completed",
            "edge_mask_type": edge_mask_type,
            "node_mask_shape": list(node_mask.shape) if node_mask is not None else None,
            "edge_mask_shape": list(edge_mask.shape) if edge_mask is not None else None,
        }

    try:
        return _run("object")
    except Exception as exc:
        first_error = f"{type(exc).__name__}: {exc}"
        try:
            fallback = _run(None)
            fallback["status"] = "completed_node_only"
            fallback["edge_explainer_reason"] = first_error
            return fallback
        except Exception as fallback_exc:
            return {
                "status": "failed",
                "reason": (
                    f"edge attempt: {first_error}; node-only attempt: {type(fallback_exc).__name__}: {fallback_exc}. "
                    "This custom EGNN tower is not a PyG MessagePassing stack, so occlusion/IG results are the primary explanation."
                ),
            }


def plot_top_residues(df: pd.DataFrame, output_path: Path, value_col: str, title: str, color: str) -> None:
    top = df.sort_values(value_col, ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.barh(top["residue_label"], top[value_col], color=color)
    ax.set_xlabel(value_col.replace("_", " "))
    ax.set_title(title, fontweight="bold")
    save_figure(fig, output_path)


def plot_feature_attribution(feature_df: pd.DataFrame, output_path: Path) -> None:
    top = feature_df.sort_values("mean_abs_ig_attribution", ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.barh(top["feature"], top["mean_abs_ig_attribution"], color="#00876C")
    ax.set_xlabel("Mean |integrated gradients attribution|")
    ax.set_title("x_lock Feature Attribution", fontweight="bold")
    save_figure(fig, output_path)


def plot_counterfactual_heatmap(counter_df: pd.DataFrame, labels: list[str], output_path: Path) -> None:
    if counter_df.empty:
        return
    pivot = counter_df.pivot(index="residue_label", columns="new_amino_acid", values="counterfactual_delta")
    pivot = pivot.reindex([label for label in labels if label in pivot.index])
    fig, ax = plt.subplots(figsize=(10.5, max(3.5, 0.34 * len(pivot))))
    vmax = float(np.nanmax(np.abs(pivot.to_numpy()))) if pivot.size else 1.0
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Counterfactual Residue Swap Scan", fontweight="bold")
    cbar = plt.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("Compatibility delta")
    save_figure(fig, output_path)


def write_report(
    output_dir: Path,
    summary: ResidueExplanationSummary,
    gnn_status: dict,
) -> None:
    lines = [
        "# Residue-Level XAI Report",
        "",
        "## Biological Interpretation",
        "",
        "This analysis fixes one aptamer sequence and asks which protein-site residues and LOCK features move the compatibility score.",
        "Occlusion and counterfactual mutation are intervention-style tests that are closer to wet-lab residue perturbation than attention alone.",
        "",
        "## Problem Reformulation",
        "",
        "Input: one protein site graph and one DNA aptamer sequence.",
        "Output: compatibility score, residue attribution, feature attribution, occlusion drop, and in-silico residue swap effects.",
        "",
        "## Architecture Proposal",
        "",
        "The script wraps the full dual-tower scorer, fixes the DNA input, and explains the protein graph path into the compatibility head.",
        "",
        "## Key Results",
        "",
        f"- Sequence: `{summary.sequence}`",
        f"- Sample ID: `{summary.sample_id}`",
        f"- Baseline compatibility: `{summary.baseline_compatibility:.4f}`",
        f"- Baseline Kd proxy: `{summary.baseline_kd_proxy:.4f}`",
        f"- Top residues: `{', '.join(summary.top_residues)}`",
        f"- Top x_lock features: `{', '.join(summary.top_xlock_features)}`",
        f"- Largest occlusion drop: `{summary.largest_occlusion_drop:.4f}`",
        f"- Best counterfactual gain: `{summary.best_counterfactual_gain:.4f}`",
        "",
        "## Figures",
        "",
        "![Top IG residues](figures/top_residues_integrated_gradients.png)",
        "",
        "![Top occlusion residues](figures/top_residues_occlusion.png)",
        "",
        "![Feature attribution](figures/xlock_feature_attribution.png)",
        "",
        "![Counterfactual scan](figures/counterfactual_residue_swap_heatmap.png)",
        "",
        "## Risk and Bias Analysis",
        "",
        "- Integrated gradients depends on the zero baseline, which is interpretable as feature removal but not a physical amino-acid state.",
        "- Occlusion is an intervention on model inputs, not a wet-lab mutation.",
        "- Counterfactual amino-acid swaps change one-hot identity only; they do not rebuild 3D structure or side-chain geometry.",
        "- GNNExplainer is optional because this protein tower is a custom EGNN, not a standard PyG MessagePassing stack.",
        "",
        "## Testing Strategy",
        "",
        "Use small CPU smoke tests for shape and output validity, then run full GPU analyses on top-ranked all-site candidates.",
        "",
        "## Why This Is Logically Sound",
        "",
        "The same fixed protein-DNA pair is tested with gradient attribution, residue removal, and residue identity counterfactuals. Agreement across these views supports a robust hotspot hypothesis.",
        "",
        "## Alternative Design Comparison",
        "",
        "Attention maps are useful for generator information flow, but occlusion and counterfactual scans give stronger intervention evidence for scorer decisions.",
        "",
        "## GNNExplainer Status",
        "",
        "```json",
        json.dumps(gnn_status, indent=2),
        "```",
        "",
    ]
    (output_dir / "Residue_Level_XAI_Report.md").write_text("\n".join(lines), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Residue-level XAI for a fixed protein site and aptamer sequence.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--graph-path", default="", help="Path to a single site_graph.pt. If omitted, --dataset-path is used.")
    parser.add_argument("--dataset-path", default="03_training_data/finetune")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--sequence", default="", help="DNA sequence. If omitted, uses metadata aptamer_sequence_model.")
    parser.add_argument("--output-dir", default="07_validation/xai_reports/outputs/residue_level_xai")
    parser.add_argument("--ig-steps", type=int, default=64)
    parser.add_argument("--top-residues", type=int, default=8)
    parser.add_argument("--gnnexplainer-epochs", type=int, default=0, help="0 disables optional PyG GNNExplainer.")
    parser.add_argument("--device", default="cuda")
    return parser


def main(args: argparse.Namespace | None = None) -> Path:
    parser = build_arg_parser()
    ns = parser.parse_args() if args is None else args
    set_style()
    output_dir = Path(ns.output_dir)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    (output_dir / "tables").mkdir(parents=True, exist_ok=True)
    device = torch.device(ns.device if ns.device == "cpu" or torch.cuda.is_available() else "cpu")

    row = None
    if ns.graph_path:
        graph = load_graph(Path(ns.graph_path))
        sample_id = Path(ns.graph_path).stem
    else:
        rows, graphs = load_all_graph_rows(ns.dataset_path)
        idx = int(max(0, min(ns.sample_index, len(graphs) - 1)))
        graph = graphs[idx]
        row = rows.iloc[idx]
        sample_id = str(row.get("sample_id", f"sample_{idx}"))

    sequence = clean_sequence(ns.sequence)
    if not sequence and row is not None:
        sequence = clean_sequence(str(row.get("aptamer_sequence_model", "") or row.get("seq", "")))
    if not sequence:
        sequence = "ACGTACGTACGT"

    model = load_dual_tower(ns.checkpoint, device).eval()
    wrapper = CompatibilityGraphWrapper(model, graph, sequence, device).to(device).eval()
    x_lock = graph.get("x_lock", graph.get("x")).float().to(device)
    x_esm = graph.get("x_esm", torch.zeros((x_lock.size(0), 0), dtype=torch.float32)).float().to(device)
    if x_esm.ndim == 1:
        x_esm = x_esm.unsqueeze(-1)
    labels = residue_labels_from_graph(graph, row=row)
    labels = labels[: x_lock.size(0)]

    base_compat, base_kd = baseline_score(wrapper, x_lock, x_esm)
    ig_lock, ig_esm = integrated_gradients(wrapper, x_lock, x_esm, steps=int(ns.ig_steps))
    sal_lock, sal_esm = saliency(wrapper, x_lock, x_esm)

    residue_df = pd.DataFrame(
        {
            "residue_index": np.arange(x_lock.size(0), dtype=int),
            "residue_label": labels,
            "ig_xlock_abs_sum": np.abs(ig_lock).sum(axis=1),
            "ig_xlock_signed_sum": ig_lock.sum(axis=1),
            "ig_esm_abs_sum": np.abs(ig_esm).sum(axis=1) if ig_esm.size else np.zeros(x_lock.size(0)),
            "saliency_xlock_abs_sum": np.abs(sal_lock).sum(axis=1),
            "saliency_esm_abs_sum": np.abs(sal_esm).sum(axis=1) if sal_esm.size else np.zeros(x_lock.size(0)),
        }
    )
    residue_df["combined_ig_abs_sum"] = residue_df["ig_xlock_abs_sum"] + residue_df["ig_esm_abs_sum"]
    occlusion_df = occlusion_scan(wrapper, x_lock, x_esm, base_compat)
    residue_df = residue_df.merge(occlusion_df, on="residue_index", how="left")
    residue_df.to_csv(output_dir / "tables" / "residue_attribution.csv", index=False, encoding="utf-8-sig")

    feature_df = pd.DataFrame(
        {
            "feature_index": np.arange(len(XLOCK_FEATURE_NAMES), dtype=int),
            "feature": XLOCK_FEATURE_NAMES,
            "mean_abs_ig_attribution": np.abs(ig_lock).mean(axis=0),
            "signed_mean_ig_attribution": ig_lock.mean(axis=0),
            "mean_abs_saliency": np.abs(sal_lock).mean(axis=0),
        }
    )
    feature_df.to_csv(output_dir / "tables" / "xlock_feature_attribution.csv", index=False, encoding="utf-8-sig")

    top_indices = (
        residue_df.sort_values("combined_ig_abs_sum", ascending=False)
        .head(max(1, int(ns.top_residues)))["residue_index"]
        .astype(int)
        .tolist()
    )
    counter_df = residue_swap_scan(wrapper, x_lock, x_esm, top_indices, base_compat)
    counter_df["residue_label"] = counter_df["residue_index"].map(lambda i: labels[int(i)] if int(i) < len(labels) else f"R{int(i)+1}")
    counter_df.to_csv(output_dir / "tables" / "counterfactual_residue_swaps.csv", index=False, encoding="utf-8-sig")

    plot_top_residues(
        residue_df,
        output_dir / "figures" / "top_residues_integrated_gradients.png",
        "combined_ig_abs_sum",
        "Top Protein Residues by Integrated Gradients",
        "#C1272D",
    )
    plot_top_residues(
        residue_df,
        output_dir / "figures" / "top_residues_occlusion.png",
        "occlusion_drop",
        "Top Protein Residues by Occlusion Drop",
        "#3465A4",
    )
    plot_feature_attribution(feature_df, output_dir / "figures" / "xlock_feature_attribution.png")
    top_counter_labels = [labels[i] for i in top_indices if i < len(labels)]
    plot_counterfactual_heatmap(counter_df, top_counter_labels, output_dir / "figures" / "counterfactual_residue_swap_heatmap.png")

    gnn_status = {"status": "disabled", "reason": "--gnnexplainer-epochs was 0"}
    if int(ns.gnnexplainer_epochs) > 0:
        gnn_status = try_pyg_gnn_explainer(wrapper, x_lock, x_esm, output_dir, int(ns.gnnexplainer_epochs))

    top_residues = residue_df.sort_values("combined_ig_abs_sum", ascending=False).head(5)["residue_label"].astype(str).tolist()
    top_features = feature_df.sort_values("mean_abs_ig_attribution", ascending=False).head(5)["feature"].astype(str).tolist()
    best_gain = float(counter_df["counterfactual_delta"].max()) if not counter_df.empty else 0.0
    largest_drop = float(residue_df["occlusion_drop"].max()) if not residue_df.empty else 0.0
    summary = ResidueExplanationSummary(
        sequence=sequence,
        sample_id=sample_id,
        baseline_compatibility=base_compat,
        baseline_kd_proxy=base_kd,
        top_residues=top_residues,
        top_xlock_features=top_features,
        largest_occlusion_drop=largest_drop,
        best_counterfactual_gain=best_gain,
        interpretation=(
            "Top residues are model hotspots for this fixed aptamer-site pair. "
            "Occlusion drops are stronger intervention evidence than attention alone."
        ),
    )
    (output_dir / "summary.json").write_text(
        json.dumps({"summary": asdict(summary), "gnnexplainer": gnn_status}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_report(output_dir, summary, gnn_status)
    print(f"Residue-level XAI written to: {output_dir}")
    return output_dir


if __name__ == "__main__":
    main()
