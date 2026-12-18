# XAI Recommendation Implementation

This script implements the two intervention experiments requested in `xai_recommendation.md`.

## Evidence Chain
- Behavior-level: conditioned vs null-site generation tests whether protein context changes the generated DNA distribution.
- Causal-level: residue ablation tests which individual residue embeddings change teacher-forced DNA token probabilities.

## Run Stage
`residue-ablation`

## Residue Ablation
- Residues analyzed: `35`
- Max positive probability drop: `0.0130`
- Strongest support pair: `R2` -> position `4` base `T`
- Report: `residue_ablation/Task_Report.md`

## Outputs
- `conditioned_vs_null/`
- `residue_ablation/`