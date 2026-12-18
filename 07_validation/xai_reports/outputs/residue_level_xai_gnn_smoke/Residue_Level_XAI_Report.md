# Residue-Level XAI Report

## Biological Interpretation

This analysis fixes one aptamer sequence and asks which protein-site residues and LOCK features move the compatibility score.
Occlusion and counterfactual mutation are intervention-style tests that are closer to wet-lab residue perturbation than attention alone.

## Problem Reformulation

Input: one protein site graph and one DNA aptamer sequence.
Output: compatibility score, residue attribution, feature attribution, occlusion drop, and in-silico residue swap effects.

## Architecture Proposal

The script wraps the full dual-tower scorer, fixes the DNA input, and explains the protein graph path into the compatibility head.

## Key Results

- Sequence: `CAGCTCAGAAGCTTGATCCTGTGAGCGAAAATCCGGAGTAGAGGAGCAGCTGGGTGCTGACTCGAAGTCGTGCATCTGCA`
- Sample ID: `LIT__P11140_101_DNA_COMPLEX__S2`
- Baseline compatibility: `5.9257`
- Baseline Kd proxy: `0.3434`
- Top residues: `B:48, B:46, R28, B:47, R41`
- Top x_lock features: `Planarity, Surface Exposure, Linearity, B-factor (norm), Charge`
- Largest occlusion drop: `0.0966`
- Best counterfactual gain: `0.1771`

## Figures

![Top IG residues](figures/top_residues_integrated_gradients.png)

![Top occlusion residues](figures/top_residues_occlusion.png)

![Feature attribution](figures/xlock_feature_attribution.png)

![Counterfactual scan](figures/counterfactual_residue_swap_heatmap.png)

## Risk and Bias Analysis

- Integrated gradients depends on the zero baseline, which is interpretable as feature removal but not a physical amino-acid state.
- Occlusion is an intervention on model inputs, not a wet-lab mutation.
- Counterfactual amino-acid swaps change one-hot identity only; they do not rebuild 3D structure or side-chain geometry.
- GNNExplainer is optional because this protein tower is a custom EGNN, not a standard PyG MessagePassing stack.

## Testing Strategy

Use small CPU smoke tests for shape and output validity, then run full GPU analyses on top-ranked all-site candidates.

## Why This Is Logically Sound

The same fixed protein-DNA pair is tested with gradient attribution, residue removal, and residue identity counterfactuals. Agreement across these views supports a robust hotspot hypothesis.

## Alternative Design Comparison

Attention maps are useful for generator information flow, but occlusion and counterfactual scans give stronger intervention evidence for scorer decisions.

## GNNExplainer Status

```json
{
  "status": "failed",
  "reason": "edge attempt: ValueError: Could not compute gradients for edges. Please make sure that edges are used via message passing inside the model or disable it via `edge_mask_type=None`.; node-only attempt: AttributeError: 'GlobalStorage' object has no attribute 'edge_mask'. This custom EGNN tower is not a PyG MessagePassing stack, so occlusion/IG results are the primary explanation."
}
```
