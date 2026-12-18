# Conditioned vs Null-Site Generation Report

## Question
Does the protein site embedding change the generator's DNA distribution relative to a zero/null site embedding?

## Method
- Load the generator plus frozen scorer protein tower/site encoder.
- Generate samples with the real protein `site_emb`.
- Generate samples with an all-zero `site_emb` while preserving the same tensor and mask shape.
- Compare base frequency, per-position token probability, KL divergence, diversity, GC fraction, and optional scorer outputs.

## Summary
| Metric | Value |
|---|---:|
| Conditioned sequences | 1 |
| Null sequences | 1 |
| Target length | 15 |
| Mean conditioned length | 4.000 |
| Mean null length | 4.000 |
| Mean conditioned GC | 0.500 |
| Mean null GC | 0.750 |
| Base chi-square statistic | nan |
| Base chi-square p-value | not available |
| Mean position KL | 1.8421 |
| Max position KL | 13.8155 |
| Max-KL position | 2 |
| Conditioned distinct-1 | 0.5000 |
| Conditioned distinct-2 | 1.0000 |
| Null distinct-1 | 0.7500 |
| Null distinct-2 | 1.0000 |
| Mean conditioned compatibility | 1.7583 |
| Mean null compatibility | 3.7093 |

## Figures
![Base frequency comparison](figures/base_frequency_comparison.png)

![Per-position KL](figures/per_position_kl.png)

![Token probability shift](figures/token_probability_shift.png)

## Interpretation
This is the first causal intervention from the recommendation note: the only intended change is real site conditioning versus a zero site embedding. Larger base-frequency shifts, per-position KL, and scorer differences support the claim that protein context enters DNA generation. Near-zero shifts would indicate mostly site-independent DNA language-model behavior.

## Outputs
- `tables/generated_sequences.csv`
- `tables/base_frequency_comparison.csv`
- `tables/per_position_token_probability.csv`
- `tables/per_position_kl.csv`
- `summary.json`