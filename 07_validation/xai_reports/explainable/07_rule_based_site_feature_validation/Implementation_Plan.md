# Rule-Based Protein-Site Feature Validation Implementation Plan

## Biological Interpretation
This task validates whether model outputs align with interpretable protein-site biology: residue charge, hydrophobicity, hydrogen-bond donor/acceptor potential, aromaticity, SASA, pocketness, geometry, and local density. It intentionally avoids framing the validation around DNA GC content or G-quadruplex rules because the model is designed for general DNA aptamers, not only thrombin aptamers.

## Goal and Success Criteria
- Compute graph-level summaries of `x_lock` protein-site rule features.
- Correlate these summaries with experimental `log10(KD)` and model `kd_pred_raw`.
- Compare contact vs non-contact node feature shifts.
- Compare SHAP feature importance with rule-feature correlations.
- Produce figures and a report that explain whether model behavior follows plausible protein binding-site biology.

## Inputs and Outputs
- Inputs:
  - `explainable/KD/tables/kd_results.csv`
  - per-site graph `.pt` files referenced by `graph_path_resolved`
  - `explainable/01_scorer_shap/shap_values.npy`
- Outputs:
  - `tables/site_rule_features.csv`
  - `tables/rule_feature_correlations.csv`
  - `tables/shap_rule_feature_alignment.csv`
  - `figures/rule_feature_correlation_heatmap.png`
  - `figures/contact_vs_noncontact_rule_feature_shift.png`
  - `figures/top_rule_features_vs_model_output.png`
  - `figures/shap_rule_feature_alignment.png`
  - `Task_Report.md`

## Implementation Steps
1. Load KD result rows with valid `kd_nm`, `kd_pred_raw`, and graph path.
2. Load each graph and extract `x_lock`.
3. Summarize protein-site features using all nodes, contact nodes, and non-contact nodes.
4. Compute Spearman/Pearson correlations against model output and experimental KD.
5. Compute contact-minus-noncontact feature shifts.
6. Load SHAP values and compare rule-feature SHAP attribution with graph-level correlations.
7. Save plots and a report.

## Validation and Tests
- Confirm every summarized feature index matches `scripts/xai/common.py::XLOCK_FEATURE_NAMES`.
- Confirm sample count matches loadable graph rows.
- Confirm generated figures are non-empty.
- Interpret strong correlations as model-behavior evidence, not causal proof.

## Acceptance Criteria
- Script runs without error.
- All tables and figures exist.
- Report states biological interpretation and limitations.

## Reproducible Commands
```powershell
python explainable\07_rule_based_site_feature_validation\rule_based_site_feature_validation.py
```
