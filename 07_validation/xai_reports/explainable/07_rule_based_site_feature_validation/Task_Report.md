# Rule-Based Protein-Site Feature Validation Report

## Biological Question
Do model outputs align with interpretable protein-site rules such as charge, hydrophobicity, hydrogen-bond potential, SASA, pocketness, and local density?

This analysis intentionally focuses on protein residue/site biology rather than DNA GC content or G-quadruplex rules, because the model is a general DNA aptamer model and thrombin is only a test target.

## Dataset
- Samples analyzed: 717
- Targets represented: 224
- Source: `explainable/KD/tables/kd_results.csv` plus per-site graph `x_lock` tensors

## Top Rule Features vs Model KD Output
| Feature | Spearman | Pearson | n |
|---|---:|---:|---:|
| sasa_norm_mean | 0.172 | 0.142 | 717 |
| charge_mean | -0.109 | -0.102 | 717 |
| charge_contact_mean | -0.105 | -0.115 | 717 |
| sasa_norm_contact_mean | 0.102 | 0.113 | 717 |
| aromaticity_mean | 0.094 | 0.081 | 717 |

## Top Rule Features vs Experimental log10(KD)
| Feature | Spearman | Pearson | n |
|---|---:|---:|---:|
| sasa_norm_contact_mean | 0.118 | 0.122 | 717 |
| sasa_norm_mean | 0.117 | 0.106 | 717 |
| hydrophobicity_mean | -0.089 | -0.073 | 717 |
| charge_mean | -0.072 | -0.078 | 717 |
| charge_contact_mean | -0.068 | -0.087 | 717 |

## SHAP Alignment
SHAP feature attribution and rule-feature correlations are complementary. SHAP asks which x_lock features move the scorer; correlation asks whether graph-level biology varies with KD/model output.

| Rule feature | Mean |SHAP| | |Spearman| vs model KD |
|---|---:|---:|
| surface_exposure | 0.9160 | 0.058 |
| charge | 0.5304 | 0.109 |
| b_factor_norm | 0.4616 | 0.000 |
| density | 0.1474 | 0.032 |
| aromaticity | 0.0961 | 0.094 |
| pocketness | 0.0574 | 0.066 |
| planarity | 0.0573 | 0.000 |
| hydrophobicity | 0.0516 | 0.066 |

## Generated Figures
- `figures/rule_feature_correlation_heatmap.png`
- `figures/contact_vs_noncontact_rule_feature_shift.png`
- `figures/top_rule_features_vs_model_output.png`
- `figures/shap_rule_feature_alignment.png`

## Interpretation
A useful model should show some relationship to protein-site rules, but should not be reduced to one simple rule. Strong correlations are interpretable evidence; overly dominant single-feature correlations are potential shortcut risks.