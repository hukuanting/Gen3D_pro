# Publication XAI Panel Task Report

## Current Status
This task now generates two enhanced 2x2 panels and one final 3x3 oral-defense overview panel:

- `figure_xai_trust_chain_panel.png`: publication narrative across SHAP, attention, KD, and latent space.
- `figure_model_behavior_diagnostics_panel.png`: model-behavior diagnostics across SHAP, embedding KD locality, KNN consistency, and golden-case inference.
- `figure_ultimate_oral_defense_explainability_panel.png`: final 3x3 oral-defense overview covering scorer attribution, generator attention, contact-aware attention, KD validation, DNA latent space, embedding KNN, rule-based protein-site validation, SHAP/rule alignment, and E2E controls.

## Biological Interpretation
The panel should not imply that any single XAI method proves binding. Its purpose is to show a chain of evidence:

1. The scorer uses interpretable protein-site features.
2. The generator attends to a compact protein-site residue set.
3. KD prediction has measurable affinity signal.
4. DNA latent space can be audited for target and KD structure.

## Recommended Panel Layout
| Panel | Figure | Claim |
|---|---|---|
| A | `shap_bar_top15.png` | Protein-site features influence compatibility score |
| B | `cross_attn_residue_importance.png` | Generator conditioning is residue-aware |
| C | `kd_pred_vs_actual.png` | Predicted affinity tracks experimental KD |
| D | `dna_tsne3d_kd.png` | DNA encoder latent space is inspectable for thrombin/KD |

## Limitations
- SHAP and attention are behavioral explanations, not causal proof.
- KD validation is noisy because assay conditions differ.
- t-SNE is qualitative; quantitative claims should come from tables and metrics.

## Acceptance Criteria
- Final panel has readable labels at presentation size.
- Caption states the claim and limitation of each panel.
- Source paths are recorded so the figure can be regenerated.

## New Behavior Diagnostics Panel
The behavior diagnostics panel is meant for internal review and defense discussion. It highlights the mixed result from actual scorer inference: the model is not random, but high scores for shuffled or GC-rich controls indicate that target-specific validation still needs stronger controls.

## Final Oral-Defense Panel
The final 3x3 panel is the recommended first slide for the explainability section. It presents the full evidence chain before individual figures are discussed in detail.
