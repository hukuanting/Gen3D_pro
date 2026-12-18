# XAI Recommendation Implementation

This script implements the intervention experiments requested in `xai_recommendation.md` plus the answer-proximity control.

## Evidence Chain
- Behavior-level: conditioned vs null-site generation tests whether protein context changes the generated DNA distribution.
- Retrieval-level: answer-proximity tests whether true protein conditioning generates sequences closer to the known answer aptamer than random-site conditioning.
- Causal-level: residue ablation tests which individual residue embeddings change teacher-forced DNA token probabilities.

## Run Stage
`answer-proximity`

## Answer Proximity
- Best true edit similarity: `0.4000`
- Best random edit similarity: `0.2000`
- Mean edit-similarity delta: `0.1333`
- True hit rate: `0.0000`
- Random hit rate: `0.0000`
- Report: `answer_proximity/Task_Report.md`

## Outputs
- `conditioned_vs_null/`
- `answer_proximity/`
- `residue_ablation/`