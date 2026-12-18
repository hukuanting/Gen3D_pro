# Conditioned vs Null-Site Generation Report

## Question
Does the protein site embedding change the generator's DNA distribution relative to a zero/null site embedding?

## Method
- Generate paired samples from the same generator checkpoint.
- Use the real encoded protein-site embedding for the conditioned arm.
- Replace the site embedding with an all-zero tensor for the null arm while preserving the site mask shape.
- Compare global base frequencies, per-position token probabilities, sequence diversity, GC fraction, and scorer outputs.

## Summary
| Metric | Value |
|---|---:|
| Conditioned sequences | 64 |
| Null sequences | 64 |
| Target length | 30 |
| Mean conditioned length | 32.766 |
| Mean null length | 28.172 |
| Mean conditioned GC | 0.585 |
| Mean null GC | 0.527 |
| Mean position KL | 2.4285 |
| Max position KL | 13.8155 |
| Max-KL position | 38 |
| Mean conditioned compatibility | 3.7368 |
| Mean null compatibility | -1.0875 |

## Figures
![Base frequency comparison](figures/base_frequency_comparison.png)

![Per-position KL](figures/per_position_kl.png)

![Token probability shift](figures/token_probability_shift.png)

## Interpretation
A larger KL/token-shift signal means the protein-site embedding changes token probabilities beyond the DNA prior. Near-zero KL and similar base frequencies indicate the generator is behaving mostly like a site-independent DNA language model.

## Outputs
- `tables/generated_sequences.csv`
- `tables/base_frequency_comparison.csv`
- `tables/per_position_token_probability.csv`
- `tables/per_position_kl.csv`
- `summary.json`