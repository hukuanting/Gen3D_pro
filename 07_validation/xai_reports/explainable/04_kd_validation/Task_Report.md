# KD Validation Task Report

## Current Status
This task has usable first-pass KD validation figures and a full result table. The previous `walkthrough.md` appears to have encoding damage, so this report provides a clean interpretation.

## Biological Interpretation
KD is the quantitative binding-affinity label. A useful model should preserve monotonic affinity information: lower experimental KD should generally correspond to stronger predicted affinity. Because aptamer datasets are noisy and assay-dependent, this task emphasizes rank/correlation and baseline comparison rather than exact absolute KD prediction.

## Artifact Summary
- Valid KD rows: 717
- Targets represented: 224
- Pearson correlation between `log10(KD)` and `kd_pred_raw`: 0.5507
- Spearman correlation between `log10(KD)` and `kd_pred_raw`: 0.5632
- Main figures:
  - `kd_pred_vs_actual.png`
  - `kd_joint_tsne.png`
  - `kd_joint_umap.png`
  - `kd_per_target_box.png`
  - `kd_residuals.png`

## Top Targets By KD Row Count
| Target | Rows |
|---|---:|
| Staphylococcus aureus surface molecules | 27 |
| Hepatoma HepG2 cells, Human | 27 |
| ABF1 protein | 21 |
| HIV-1 reverse transcriptase | 19 |
| PrPSc | 17 |
| Thrombin | 15 |
| Lactoferrin | 13 |
| Abrin toxin | 13 |

## What This Supports
- The trained scorer captures a measurable affinity signal across many targets.
- Spearman correlation being similar to Pearson suggests the model preserves rank order, not only linear scale.
- The validation should be presented with baselines: random model establishes non-randomness; shuffled DNA estimates the added value of DNA sequence specificity.

## New Embedding Diagnostics
Additional diagnostics were generated from saved intermediate embeddings in `kd_results.csv`:

- `embedding_diagnostics/embedding_modality_pca_kd.png`
- `embedding_diagnostics/embedding_knn_kd_consistency.png`
- `embedding_diagnostics/embedding_signal_summary.png`
- `embedding_diagnostics/embedding_diagnostics_metrics.csv`
- `embedding_diagnostics/embedding_diagnostics_report.md`

The KNN locality test asks whether nearby points in an embedding space have similar experimental KD. Results:

| Embedding | KNN Pearson | KNN Spearman | MAE log10(KD) | Target silhouette |
|---|---:|---:|---:|---:|
| site_emb | 0.483 | 0.465 | 0.742 | 0.196 |
| dna_emb | 0.860 | 0.805 | 0.257 | 0.269 |
| joint_emb | 0.537 | 0.506 | 0.714 | 0.220 |

Interpretation: the DNA embedding has the strongest local KD organization in this saved result table. This is useful, but should be interpreted carefully because aptamer sequence identity, target family, and KD label distribution can be entangled. It supports "the learned DNA representation is affinity-informative"; it does not prove target-specific causal binding.

## Limitations
- KD values may come from heterogeneous assays and conditions.
- A strong shuffled-DNA baseline means the protein/site tower carries substantial prior affinity information.
- Residual plots should be used to discuss regression-to-the-mean and target-specific calibration errors.
- The strong `dna_emb` locality result should be checked against leakage controls and split-aware evaluation before being used as a final claim.

## Review Checklist
- Use `kd_pred_vs_actual.png` as the primary KD validation figure.
- Use `kd_residuals.png` when discussing calibration limitations.
- Keep the conclusion precise: the model is affinity-informative, not assay-perfect.
