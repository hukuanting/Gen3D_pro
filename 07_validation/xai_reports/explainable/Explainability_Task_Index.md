# Explainability Task Index

This index summarizes the explainability work products and the biological question each task answers.

## Task 01 - Scorer SHAP

- Folder: `01_scorer_shap`
- Main outputs: `shap_bar_top15.png`, `shap_summary_beeswarm_publication.png`
- Question: Which protein-site graph features move the compatibility scorer?
- Key result: surface exposure, charge, B-factor, arginine identity, and local density are among the strongest scorer features.
- Interpretation: the scorer uses biologically meaningful protein-site features, but SHAP remains model-behavior evidence rather than causal residue proof.

## Task 02 - Generator Attention

- Folder: `02_generator_attention`
- Main outputs: `generator_attention_heatmap.png`, `contact_aware/all_sites_contact_attention_summary.png`
- Question: Does generator cross-attention align with protein residues and known contacts?
- Key result: S1/S2 contact-aware analysis does not show significant enrichment of contact residues in attention.
- Interpretation: cross-attention supports broad protein-site conditioning, but should not be overclaimed as a direct contact detector.

## Task 03 - DNA Latent Space

- Folder: `03_dna_latent_space`
- Main output: `dna_tsne3d_kd.png`
- Question: Does the DNA encoder produce a structured latent representation?
- Key result: thrombin samples can be visually inspected against other targets, with thrombin KD represented by color and other targets as grey controls.
- Interpretation: useful as representation-level evidence, but t-SNE must be interpreted with KD and embedding diagnostics.

## Task 04 - KD And Embedding Validation

- Folder: `04_kd_validation`
- Main outputs: `kd_scatter.png`, `kd_residuals.png`, `embedding_diagnostics/*`
- Question: Do model outputs and intermediate embeddings preserve affinity-related signal?
- Key result: model raw prediction vs log10(KD) shows Pearson 0.5507 and Spearman 0.5632. DNA embedding KNN consistency is strongest with Spearman 0.805.
- Interpretation: the model has non-random affinity signal, but DNA embedding strength also requires leakage and sequence-family bias controls.

## Task 05 - E2E Behavior Validation

- Folder: `05_e2e_behavior_validation`
- Main output: `golden_case_score_plot.png`
- Question: Do biologically different inputs produce structured output differences?
- Key result: TBA-like and motif-destroyed controls show expected differences, while shuffled/unrelated controls expose false-positive and sequence-prior risks.
- Interpretation: model behavior is not random, but still requires stricter negative controls.

## Task 06 - Publication XAI Panel

- Folder: `06_publication_xai_panel`
- Main outputs: `figure_xai_trust_chain_panel.png`, `figure_model_behavior_diagnostics_panel.png`, `figure_ultimate_oral_defense_explainability_panel.png`
- Question: Can the explainability evidence be organized into a publication/defense figure set?
- Key result: multi-panel summaries assemble scorer, generator, contact-aware attention, KD, latent, embedding, rule-based protein-site validation, and behavior diagnostics.
- Interpretation: useful for oral defense narrative and thesis figures.

## Task 07 - Rule-Based Protein-Site Feature Validation

- Folder: `07_rule_based_site_feature_validation`
- Main outputs:
  - `figures/rule_feature_correlation_heatmap.png`
  - `figures/contact_vs_noncontact_rule_feature_shift.png`
  - `figures/top_rule_features_vs_model_output.png`
  - `figures/shap_rule_feature_alignment.png`
  - `tables/rule_feature_correlations.csv`
  - `tables/shap_rule_feature_alignment.csv`
- Question: Do model outputs correlate with interpretable protein-site rules such as residue charge, hydrophobicity, hydrogen-bond capacity, SASA, pocketness, and local density?
- Key result: top model-output correlations include `sasa_norm_mean` Spearman 0.172, `charge_mean` -0.109, `charge_contact_mean` -0.105, `sasa_norm_contact_mean` 0.102, and `aromaticity_mean` 0.094.
- Interpretation: rule-based validation should focus on protein-site residue chemistry and geometry, not GC content or G4, because the model is a general DNA aptamer model and thrombin is only a test target.

## Task 08 - Conditioned vs Null-Site Generation

- Folder: `08_conditioned_null_generation`
- Main script: `conditioned_null_generation.py`
- Main outputs:
  - `figures/base_frequency_comparison.png`
  - `figures/per_position_kl.png`
  - `figures/token_probability_shift.png`
  - `tables/generated_sequences.csv`
  - `tables/per_position_token_probability.csv`
- Question: Does the real protein-site embedding change the generator distribution compared with a zero/null site embedding?
- Key result: on the default thrombin site, conditioned generation produced higher mean scorer compatibility than null generation (3.737 vs -1.088) and non-zero per-position divergence (mean KL 2.429).
- Interpretation: conditioned-vs-null divergence is behavior-level evidence that protein context enters generation. It is stronger than raw attention, but residue-level causality is addressed by Task 09.

## Task 09 - Residue Ablation XAI

- Folder: `09_residue_ablation`
- Main script: `residue_ablation_xai.py`
- Main outputs:
  - `figures/residue_ablation_heatmap.png`
  - `figures/top_causal_pairs.png`
  - `tables/residue_ablation_impact.csv`
  - `tables/top_causal_pairs.csv`
- Question: Which protein residues causally change teacher-forced DNA base probabilities when individually masked?
- Key result: on the default thrombin site and TBA-like sequence, the largest observed-base probability change was 0.0258 at residue `R2` -> DNA position 12 (`T`).
- Interpretation: residue ablation provides token-level causal sensitivity evidence linking specific protein-site residues to DNA base choices.

## Oral Defense Script

- File: `Ultimate_Oral_Defense_Script_Explainability.md`
- Status: updated to emphasize general aptamer-model explainability, protein-site rule-based validation, S1/S2 contact-aware attention, KD validation, embedding diagnostics, and E2E behavior controls.

## Curation Report

- File: `Curation_Report.md`
- Status: legacy duplicate folders were removed after useful scripts were moved into the numbered task folders.
