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
| Cases | 100 |
| Conditioned sequences | 100 |
| Null sequences | 100 |
| Random-conditioned sequences | 100 |
| k-mer k | 3 |
| Hit similarity threshold | 0.700 |
| Mean conditioned edit similarity | 0.4253 |
| Mean null edit similarity | 0.3924 |
| Mean random edit similarity | 0.3902 |
| Mean conditioned k-mer Jaccard | 0.3448 |
| Mean null k-mer Jaccard | 0.3204 |
| Mean random k-mer Jaccard | 0.3037 |
| Conditioned hit rate | 0.0600 |
| Null hit rate | 0.0400 |
| Random hit rate | 0.0200 |
| Mean delta conditioned - null | 0.0329 |
| Mean delta conditioned - random | 0.0351 |
| Win rate vs null | 0.5500 |
| Win rate vs random | 0.5600 |
| Paired sign-flip p-value vs null | 0.004498 |
| Paired sign-flip p-value vs random | 0.004498 |
| Wilcoxon p-value vs null | 0.001 |
| Wilcoxon p-value vs random | 0.01602 |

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