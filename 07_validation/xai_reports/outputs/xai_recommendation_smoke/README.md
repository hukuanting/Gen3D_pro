# XAI Recommendation Implementation

This script implements the two intervention experiments requested in `xai_recommendation.md`.

## Evidence Chain
- Behavior-level: conditioned vs null-site generation tests whether protein context changes the generated DNA distribution.
- Causal-level: residue ablation tests which individual residue embeddings change teacher-forced DNA token probabilities.

## Run Stage
`conditioned-null`

## Conditioned vs Null
- Mean position KL: `1.8421`
- Max-KL position: `2`
- Mean conditioned GC: `0.5000`
- Mean null GC: `0.7500`
- Report: `conditioned_vs_null/Task_Report.md`

## Outputs
- `conditioned_vs_null/`
- `residue_ablation/`