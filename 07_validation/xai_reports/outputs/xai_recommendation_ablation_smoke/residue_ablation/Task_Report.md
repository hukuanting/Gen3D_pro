# Residue Ablation XAI Report

## Question
Which protein residues causally affect DNA token probabilities during teacher-forced generation?

## Method
- Load the generator plus frozen scorer protein tower/site encoder.
- Encode the protein site into per-residue/node embeddings with `encode_dense()`.
- Teacher-force one known aptamer sequence and record baseline token probabilities.
- Zero one residue embedding at a time and re-run the teacher-forced forward pass.
- Record the probability drop for every residue x DNA-position pair.

## Summary
| Metric | Value |
|---|---:|
| Sequence length | 4 |
| Residues analyzed | 35 |
| Max positive probability drop | 0.0130 |
| Strongest support residue | R2 |
| Strongest support DNA position | 4 |
| Strongest support base | T |
| Max absolute probability drop | 0.0130 |
| Strongest absolute-change residue | R2 |
| Strongest absolute-change DNA position | 4 |
| Strongest absolute-change base | T |
| Mean absolute probability drop | 0.0027 |

## Figures
![Residue ablation heatmap](figures/residue_ablation_heatmap.png)

![Top causal pairs](figures/top_causal_pairs.png)

## Interpretation
This is the second causal intervention from the recommendation note: each forward pass masks exactly one protein-site residue embedding. A positive probability_drop means the residue supports the observed DNA base; large absolute drops mark residue-position pairs where token selection is most sensitive to protein context.

## Outputs
- `tables/residue_ablation_impact.csv`
- `tables/top_causal_pairs.csv`
- `summary.json`