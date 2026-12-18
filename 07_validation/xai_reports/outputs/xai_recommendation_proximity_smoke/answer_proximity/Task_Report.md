# Answer-Proximity Retrieval Report

## Question
Does true protein conditioning generate sequences closer to the known answer aptamer than random-site conditioning?

## Method
- Generate repeated samples with the answer protein/site embedding.
- Generate repeated samples with embeddings from random unrelated protein sites.
- Compare each generated sequence to the answer aptamer using normalized edit similarity and k-mer Jaccard similarity.
- Visualize retrieval behavior with a best-so-far curve, distribution plot, sequence-neighborhood map, and top alignment heatmap.

## Summary
| Metric | Value |
|---|---:|
| True-conditioned sequences | 2 |
| Random-conditioned sequences | 2 |
| Random condition graphs | 2 |
| k-mer k | 3 |
| Hit similarity threshold | 0.700 |
| Best true edit similarity | 0.4000 |
| Best random edit similarity | 0.2000 |
| Mean true edit similarity | 0.3333 |
| Mean random edit similarity | 0.2000 |
| Mean true k-mer Jaccard | 0.3889 |
| Mean random k-mer Jaccard | 0.0000 |
| True hit rate | 0.0000 |
| Random hit rate | 0.0000 |
| Mean edit-similarity delta | 0.1333 |
| Permutation p-value | 0.2727 |
| Mann-Whitney p-value | 0.1103 |

## Figures
![Best-so-far answer retrieval](figures/best_so_far_answer_similarity.png)

![Similarity distribution](figures/edit_similarity_distribution.png)

![Sequence proximity map](figures/answer_proximity_mds.png)

![Top alignment heatmap](figures/top_alignment_heatmap.png)

## Interpretation
This figure tests whether protein conditioning moves generation toward the known answer aptamer neighborhood. The strongest visual evidence is a true-conditioned best-so-far curve above the random-conditioned curve, plus a right-shifted similarity distribution or true-conditioned points clustering nearer the answer marker.

## Outputs
- `tables/generated_answer_proximity.csv`
- `tables/random_condition_graphs.csv`
- `summary.json`