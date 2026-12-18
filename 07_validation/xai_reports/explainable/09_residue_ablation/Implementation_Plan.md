# Residue Ablation XAI Implementation Plan

## Goal
Move beyond attention/correlation by testing whether individual protein residue embeddings causally affect generated DNA token probabilities.

## Method
- Load the generator checkpoint and scorer checkpoint.
- Encode a protein-site graph with `protein_tower.encode_dense()` to obtain `[batch, residue, hidden]` conditioning tokens.
- Run teacher-forced generation on a fixed aptamer sequence.
- For each residue, zero that residue embedding and re-run the forward pass.
- Record `P(observed base | full site) - P(observed base | residue masked)` for every residue x DNA position.

## Outputs
- `tables/residue_ablation_impact.csv`
- `tables/top_causal_pairs.csv`
- `figures/residue_ablation_heatmap.png`
- `figures/top_causal_pairs.png`
- `summary.json`
- `Task_Report.md`

## Reproducible Command
```powershell
python XAI\explainable\09_residue_ablation\residue_ablation_xai.py `
  --generator_ckpt checkpoints\generator_conditional_official_v3\best.pt `
  --scorer_ckpt checkpoints\finetune_all_official_v6\best.pt `
  --target_query Thrombin `
  --sequence GGTTGGTGTGGTTGG `
  --device cuda
```

## Acceptance Criteria
- Residue masking changes only one site token at a time.
- Outputs include both full matrix data and a ranked top-pairs table.
- Top pairs are annotated with residue chemistry features when `x_lock` is available.
