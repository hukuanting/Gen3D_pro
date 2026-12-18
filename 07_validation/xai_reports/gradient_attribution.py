from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore", message="enable_nested_tensor is True.*", category=UserWarning)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.xai.common import XLOCK_FEATURE_NAMES, load_all_graph_rows, load_dual_tower
from scripts.xai.scorer_shap_wrapper import ScorerXLockMeanWrapper


FIG_DPI = 300


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    try:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    finally:
        plt.close(fig)


def vanilla_saliency(model: torch.nn.Module, samples: torch.Tensor) -> np.ndarray:
    model.eval()
    x = samples.detach().clone().requires_grad_(True)
    y = model(x).sum()
    grad = torch.autograd.grad(y, x, retain_graph=False)[0]
    return grad.detach().cpu().numpy()


def integrated_gradients(
    model: torch.nn.Module,
    samples: torch.Tensor,
    baseline: torch.Tensor,
    steps: int = 64,
) -> np.ndarray:
    model.eval()
    total = torch.zeros_like(samples)
    for alpha in torch.linspace(0.0, 1.0, steps, device=samples.device):
        x = (baseline + alpha * (samples - baseline)).detach().clone().requires_grad_(True)
        y = model(x).sum()
        grad = torch.autograd.grad(y, x, retain_graph=False)[0]
        total = total + grad
    avg_grad = total / float(max(steps, 1))
    return ((samples - baseline) * avg_grad).detach().cpu().numpy()


def expected_gradients(
    model: torch.nn.Module,
    samples: torch.Tensor,
    background: torch.Tensor,
    draws: int = 32,
) -> np.ndarray:
    model.eval()
    attrs = []
    for sample in samples:
        total = torch.zeros_like(sample)
        for _ in range(max(1, draws)):
            base = background[torch.randint(0, background.size(0), (1,), device=background.device)].squeeze(0)
            alpha = torch.rand((), device=background.device)
            x = (base + alpha * (sample - base)).unsqueeze(0).detach().requires_grad_(True)
            y = model(x).sum()
            grad = torch.autograd.grad(y, x, retain_graph=False)[0].squeeze(0)
            total = total + (sample - base) * grad
        attrs.append((total / float(max(1, draws))).detach().cpu().numpy())
    return np.stack(attrs, axis=0)


def plot_attribution_summary(values: np.ndarray, title: str, output_path: Path) -> None:
    mean_abs = np.nanmean(np.abs(values), axis=0)
    signed = np.nanmean(values, axis=0)
    order = np.argsort(mean_abs)[::-1][:15][::-1]
    colors = ["#C1272D" if signed[i] >= 0 else "#3465A4" for i in order]
    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    ax.barh([XLOCK_FEATURE_NAMES[i] for i in order], mean_abs[order], color=colors)
    ax.set_xlabel("Mean |attribution|")
    ax.set_title(title, fontweight="bold")
    save_figure(fig, output_path)


def main(args: argparse.Namespace | None = None) -> Path:
    parser = build_arg_parser()
    ns = parser.parse_args() if args is None else args
    out_dir = Path(ns.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(ns.device if ns.device == "cpu" or torch.cuda.is_available() else "cpu")

    model = load_dual_tower(ns.checkpoint, device)
    rows, graphs = load_all_graph_rows(ns.dataset_path)
    n_background = min(ns.n_background, len(graphs) - 1)
    n_test = min(ns.n_test, len(graphs) - n_background)
    if n_background <= 0 or n_test <= 0:
        raise RuntimeError("Need at least one background graph and one test graph.")

    bg_graphs = graphs[:n_background]
    test_graphs = graphs[n_background : n_background + n_test]
    test_rows = rows.iloc[n_background : n_background + n_test].copy()
    ref_sequence = str(test_rows.iloc[0].get("aptamer_sequence_model", "") or "ACGTACGTACGTACG")

    background = torch.stack([g.get("x_lock", g.get("x")).float().mean(dim=0) for g in bg_graphs]).to(device)
    samples = torch.stack([g.get("x_lock", g.get("x")).float().mean(dim=0) for g in test_graphs]).to(device)
    baseline = background.mean(dim=0, keepdim=True).expand_as(samples)
    wrapper = ScorerXLockMeanWrapper(model, test_graphs[0], ref_sequence, device).to(device).eval()

    saliency = vanilla_saliency(wrapper, samples)
    ig = integrated_gradients(wrapper, samples, baseline, steps=ns.ig_steps)
    eg = expected_gradients(wrapper, samples, background, draws=ns.expected_gradient_draws)

    np.save(out_dir / "saliency_values.npy", saliency)
    np.save(out_dir / "integrated_gradients_values.npy", ig)
    np.save(out_dir / "expected_gradients_values.npy", eg)
    np.save(out_dir / "test_xlocks.npy", samples.detach().cpu().numpy())
    test_rows.to_csv(out_dir / "test_rows.csv", index=False, encoding="utf-8-sig")

    plot_attribution_summary(saliency, "Vanilla Saliency: Protein-Site Features", out_dir / "saliency_top_features.png")
    plot_attribution_summary(ig, "Integrated Gradients: Protein-Site Features", out_dir / "integrated_gradients_top_features.png")
    plot_attribution_summary(eg, "Expected Gradients: Protein-Site Features", out_dir / "expected_gradients_top_features.png")

    report = [
        "# Gradient Attribution Report",
        "",
        "This report compares three gradient-based feature attribution methods for the scorer wrapper.",
        "",
        "## Methods",
        "",
        "- Vanilla saliency: local gradient of compatibility logit with respect to mean `x_lock` site features.",
        "- Integrated gradients: path integral from background mean feature vector to each sample.",
        "- Expected gradients: randomized baseline variant that approximates SHAP-style gradient attribution.",
        "",
        "## Biological Interpretation",
        "",
        "Agreement across methods strengthens confidence that the scorer repeatedly uses the same protein-site chemistry and geometry features.",
        "Disagreement identifies model regions where attribution is unstable and should be checked with perturbation or occlusion tests.",
    ]
    (out_dir / "Gradient_Attribution_Report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Gradient attribution written to: {out_dir}")
    return out_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute saliency and integrated gradients for the aptamer compatibility scorer.")
    parser.add_argument("--checkpoint", required=True, help="Path to trained scorer checkpoint.")
    parser.add_argument("--dataset-path", required=True, help="Finetune feature dataset folder containing metadata.parquet.")
    parser.add_argument("--output-dir", default="07_validation/xai_reports/outputs/gradient_attribution")
    parser.add_argument("--n-background", type=int, default=50)
    parser.add_argument("--n-test", type=int, default=100)
    parser.add_argument("--ig-steps", type=int, default=64)
    parser.add_argument("--expected-gradient-draws", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    return parser


if __name__ == "__main__":
    main()
