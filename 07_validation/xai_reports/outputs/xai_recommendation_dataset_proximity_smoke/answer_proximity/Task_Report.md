# Dataset-Level Answer-Proximity Report

## Question
Across many site/answer pairs, does true protein conditioning generate sequences closer to each case's own answer aptamer than null or random-site conditioning?

## Method
- Sample many rows from the finetune metadata; each row supplies `site_i + answer aptamer_i`.
- For each case, generate one sequence with the true site embedding.
- For the same case, generate one sequence with a zero/null embedding of the same shape.
- Optionally generate one sequence with a random real site embedding from another case.
- Compare every generated sequence to that case's own answer aptamer using edit similarity and k-mer Jaccard similarity.

## Summary
| Metric | Value |
|---|---:|
| Cases | 3 |
| Conditioned sequences | 3 |
| Null sequences | 3 |
| Random-conditioned sequences | 3 |
| k-mer k | 3 |
| Hit similarity threshold | 0.700 |
| Mean conditioned edit similarity | 0.0778 |
| Mean null edit similarity | 0.0778 |
| Mean random edit similarity | 0.0778 |
| Mean conditioned k-mer Jaccard | 0.0725 |
| Mean null k-mer Jaccard | 0.0362 |
| Mean random k-mer Jaccard | 0.0723 |
| Conditioned hit rate | 0.0000 |
| Null hit rate | 0.0000 |
| Random hit rate | 0.0000 |
| Mean delta conditioned - null | 0.0000 |
| Mean delta conditioned - random | 0.0000 |
| Win rate vs null | 0.0000 |
| Win rate vs random | 0.0000 |
| Paired sign-flip p-value vs null | 1 |
| Paired sign-flip p-value vs random | 1 |
| Wilcoxon p-value vs null | 1 |
| Wilcoxon p-value vs random | 1 |

## Figures
![Paired conditioned-vs-null scatter](figures/paired_conditioned_vs_null_scatter.png)

![Per-case conditioned advantage](figures/conditioned_minus_null_delta.png)

![Similarity distribution](figures/edit_similarity_distribution.png)

![Case similarity heatmap](figures/case_similarity_heatmap.png)

## Interpretation
This dataset-level test avoids over-centering on a single Thrombin/HD1 example. Each point is a different site-answer pair, so evidence comes from paired within-case comparisons. The strongest visual evidence is conditioned points above the diagonal in the paired scatter and mostly positive conditioned-minus-null deltas.

## Outputs
- `tables/answer_proximity_cases.csv`
- `tables/generated_answer_proximity.csv`
- `tables/paired_answer_proximity.csv`
- `summary.json`