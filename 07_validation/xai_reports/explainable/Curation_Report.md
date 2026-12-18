# Explainable Folder Curation Report

## Purpose

The `explainable` folder was reorganized so the oral-defense narrative is based on one clean task sequence rather than mixed legacy outputs.

## Retained Main Structure

The current reportable structure is:

- `01_scorer_shap`: scorer feature attribution
- `02_generator_attention`: generator cross-attention and contact-aware attention
- `03_dna_latent_space`: DNA latent-space visualization
- `04_kd_validation`: KD validation and embedding diagnostics
- `05_e2e_behavior_validation`: golden-case E2E controls
- `06_publication_xai_panel`: publication and defense summary panels
- `07_rule_based_site_feature_validation`: protein-site rule-based validation

## Removed Legacy Duplicates

The following old folders were removed after their useful outputs were confirmed to be duplicated or superseded by the numbered tasks:

- `xai/`
- `KD/`
- `DNA_latent/`

Two scripts were preserved before removal:

- `DNA_latent/visualize_dna_latent_space.py` moved to `03_dna_latent_space/visualize_dna_latent_space.py`
- `KD/visualize_kd.py` moved to `04_kd_validation/visualize_kd.py`

Generated `__pycache__` folders were removed.

## Main Defense Artifact

The main oral-defense script is:

- `Ultimate_Oral_Defense_Script_Explainability.md`

The recommended overview figure is:

- `06_publication_xai_panel/figure_ultimate_oral_defense_explainability_panel.png`

## Scientific Framing

The cleaned narrative intentionally treats this as a general DNA aptamer model. Thrombin is used as a concrete validation target, but the rule-based explainability focus is protein-site residue chemistry and geometry, not thrombin-specific GC/G4 behavior.
