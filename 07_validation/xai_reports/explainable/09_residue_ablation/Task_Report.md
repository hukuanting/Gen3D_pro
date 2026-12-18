# Residue Ablation XAI Report

## Question
Which protein residues causally affect the probability of each DNA base during teacher-forced generation?

## Method
- Encode the protein site into per-residue/node embeddings using `encode_dense()`.
- Run teacher-forced generation on a fixed DNA sequence to record baseline observed-base probabilities.
- For each residue, zero only that residue's embedding and re-run the teacher-forced forward pass.
- Record the probability drop for every residue x DNA-position pair.

## Summary
| Metric | Value |
|---|---:|
| Sequence length | 15 |
| Residues analyzed | 35 |
| Max absolute probability drop | 0.0258 |
| Strongest residue | R2 |
| Strongest DNA position | 12 |
| Strongest observed base | T |
| Mean absolute probability drop | 0.0021 |

## Figures
![Residue ablation heatmap](figures/residue_ablation_heatmap.png)

![Top causal pairs](figures/top_causal_pairs.png)

## Interpretation
A positive probability_drop means masking that residue reduced the probability of the observed DNA base. Large absolute drops identify residue-position pairs where the generated token is most sensitive to the protein-site representation.

## Outputs
- `tables/residue_ablation_impact.csv`
- `tables/top_causal_pairs.csv`
- `summary.json`