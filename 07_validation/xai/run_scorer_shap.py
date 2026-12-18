from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.xai.common import load_all_graph_rows, load_dual_tower
from scripts.xai.scorer_shap_wrapper import ScorerXLockMeanWrapper


def _fallback_expected_gradients(model, background, samples, nsamples: int = 32) -> np.ndarray:
    attrs = []
    bg = background.detach()
    for x in samples.detach():
        total = torch.zeros_like(x)
        for i in range(max(1, int(nsamples))):
            baseline = bg[torch.randint(0, bg.size(0), (1,), device=bg.device)].squeeze(0)
            alpha = torch.rand((), device=bg.device)
            interp = (baseline + alpha * (x - baseline)).unsqueeze(0).detach().requires_grad_(True)
            y = model(interp).sum()
            grad = torch.autograd.grad(y, interp, retain_graph=False)[0].squeeze(0)
            total = total + (x - baseline) * grad
        attrs.append((total / float(max(1, int(nsamples)))).detach().cpu().numpy())
    return np.stack(attrs, axis=0)


def main(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")

    model = load_dual_tower(args.checkpoint, device)
    df, graphs = load_all_graph_rows(args.dataset_path)
    n_background = min(args.n_background, len(graphs))
    n_test = min(args.n_test, max(0, len(graphs) - n_background))
    if n_background <= 0 or n_test <= 0:
        raise RuntimeError("Need at least one background graph and one test graph.")

    bg_graphs = graphs[:n_background]
    test_graphs = graphs[n_background:n_background + n_test]
    test_rows = df.iloc[n_background:n_background + n_test]
    ref_sequence = str(test_rows.iloc[0].get("aptamer_sequence_model", "") or "ACGTACGTACGTACG")

    background = torch.stack([g.get("x_lock", g.get("x")).float().mean(dim=0) for g in bg_graphs]).to(device)
    test_xlocks = torch.stack([g.get("x_lock", g.get("x")).float().mean(dim=0) for g in test_graphs]).to(device)

    wrapper = ScorerXLockMeanWrapper(model, test_graphs[0], ref_sequence, device).to(device).eval()
    try:
        import shap  # type: ignore
        explainer = shap.GradientExplainer(wrapper, background)
        shap_values = explainer.shap_values(test_xlocks)
        shap_values = np.asarray(shap_values)
        method = "shap.GradientExplainer"
    except Exception as exc:
        print(f"[xai] SHAP unavailable or failed ({exc}); using expected-gradients fallback.")
        shap_values = _fallback_expected_gradients(wrapper, background, test_xlocks, nsamples=args.nsamples)
        method = "expected_gradients_fallback"

    if shap_values.ndim == 3 and shap_values.shape[0] == 1:
        shap_values = shap_values[0]
    np.save(out_dir / "shap_values.npy", shap_values)
    np.save(out_dir / "test_xlocks.npy", test_xlocks.detach().cpu().numpy())
    test_rows.to_csv(out_dir / "test_rows.csv", index=False, encoding="utf-8-sig")
    (out_dir / "shap_method.txt").write_text(method, encoding="utf-8")
    print(f"Saved scorer attributions to {out_dir} with method={method}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--n_background", type=int, default=50)
    parser.add_argument("--n_test", type=int, default=100)
    parser.add_argument("--nsamples", type=int, default=32)
    parser.add_argument("--output_dir", default="06_inference/outputs/xai/scorer")
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())

