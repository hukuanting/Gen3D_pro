# Scorer SHAP Task Report

## Current Status
This task has usable first-pass results. The scorer attribution artifacts were generated with `shap.GradientExplainer` and copied into this task folder for review and publication packaging.

## Biological Interpretation
The scorer is not explaining the DNA sequence directly here. It is explaining which protein-site `x_lock` features move the compatibility logit. The strongest current signals are surface exposure, charge, B-factor, arginine identity, and local density. This is biologically coherent for aptamer binding because nucleic-acid binding surfaces are often solvent-exposed, electrostatically biased, and enriched in positively charged residues.

## Artifact Summary
- Test samples: 100
- Protein-site feature dimension: 33
- SHAP tensor shape: `[100, 33, 1]`
- Method: `shap.GradientExplainer`
- Main figures:
  - `shap_bar_top15.png`
  - `shap_summary_beeswarm.png`
  - `shap_summary_beeswarm_publication.png`
  - `shap_dependence_top2.png`
  - `shap_waterfall_high_score.png`
  - `shap_waterfall_low_score.png`
  - `regenerate_shap_beeswarm.py`

## Top Attribution Features
| Rank | Feature | Mean absolute attribution |
|---:|---|---:|
| 1 | Surface Exposure | 0.9160 |
| 2 | Charge | 0.5304 |
| 3 | B-factor (norm) | 0.4616 |
| 4 | AA_ARG | 0.2104 |
| 5 | Density | 0.1474 |
| 6 | AA_ALA | 0.1103 |
| 7 | AA_HIS | 0.0975 |
| 8 | Aromaticity | 0.0961 |
| 9 | AA_LEU | 0.0801 |
| 10 | AA_PHE | 0.0740 |

## What This Supports
- The scorer is using interpretable surface and residue-chemistry features, not only opaque embeddings.
- Charge and arginine attribution are consistent with protein-DNA binding intuition.
- Surface exposure being top-ranked is plausible: buried residues should not dominate aptamer contact prediction.
- The beeswarm plot shows both direction and distribution of feature impact. Each point is one held-out protein-site sample; red/blue color encodes high/low feature value.

## Limitations
- SHAP describes model behavior, not causal biology.
- This is graph-level / feature-level attribution, not residue-by-residue causal perturbation.
- Target-specific SHAP should be added before making strong claims about thrombin or any single target family.

## Review Checklist
- Confirm the plotted feature labels match `scripts/xai/common.py::XLOCK_FEATURE_NAMES`.
- Confirm `test_rows.csv` rows are traceable to graph paths.
- Use `shap_bar_top15.png` for the primary publication panel; use beeswarm as supplemental evidence.
- Use `shap_summary_beeswarm_publication.png` when the defense needs to explain whether high or low feature values push the model output.
