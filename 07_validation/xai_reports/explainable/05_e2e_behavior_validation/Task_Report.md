# E2E Behavior Validation Task Report

## Current Status
This task now has a first-pass golden-case inference run. The runner loads the trained scorer checkpoint, selects one existing thrombin site graph and one unrelated site graph from `kd_results.csv`, scores the golden-case sequence controls, and writes a score table plus comparison plot.

## Biological Interpretation
E2E validation treats the trained model as a black box and asks whether controlled input changes produce biologically sensible output changes. This is stronger than visual inspection but weaker than wet-lab validation. The core question is: do known binders, negative controls, shuffled sequences, motif mutations, and target swaps produce ordered behavior rather than random output?

## Current Evidence From Existing Artifacts
- KD validation has 717 valid labeled rows across 224 targets.
- KD correlation is positive: Pearson 0.5507 and Spearman 0.5632.
- DNA latent-space audit has 958 DNA samples and 83 thrombin samples.
- Golden-case scorer inference produced 14 predictions: 7 sequence controls against a thrombin site and the same 7 against an unrelated site.
- These support non-random, inspectable behavior, but do not yet prove all metamorphic relations.

## Golden-Case Inference Results
| Case | Type | Thrombin score | Unrelated score | Interpretation |
|---|---|---:|---:|---|
| thrombin_tba_15 | known_positive | 4.254 | 2.412 | Correct target higher than unrelated site |
| thrombin_hd22_like | known_positive | -0.094 | 4.270 | Fails this chosen-site specificity check |
| thrombin_tba_shuffle | shuffled_control | 4.392 | 2.783 | Shuffled control remains high; sequence-order specificity is weak here |
| thrombin_tba_g_mut | motif_mutation | 1.368 | 3.303 | Mutation lowers thrombin score vs TBA, but unrelated site score is high |
| random_len15 | random_control | 0.455 | 4.961 | Random control exposes unrelated-site false-positive risk |
| random_gc_matched | gc_matched_control | 3.821 | 2.143 | GC/G-rich control remains high for thrombin site |
| target_swap_tba | target_swap | 4.254 | 2.412 | Same as TBA target-swap pair |

The result is scientifically useful precisely because it is mixed: some relations pass, while shuffled and GC-rich controls show that the scorer may reward broad G-rich/aptamer-like sequence priors and site priors rather than strict thrombin-specific binding.

## Required E2E Relations
| Test | Expected relation | Status |
|---|---|---|
| Determinism | Same input and seed gives same output | Pending runner |
| Positive vs random negative | Known binder scores above random DNA | Golden cases defined |
| Shuffled DNA | Original binder should usually outperform shuffled control | Pending runner |
| Motif mutation | Motif-destroyed sequence should score lower | Golden cases defined |
| Target swap | Correct target should score above unrelated target | Pending runner |
| KD rank | Lower KD should rank stronger than higher KD | Partially supported by KD validation |
| Leakage controls | Length/GC-matched random DNA should not match positives | Pending runner |

## What This Supports
- The project now has an explicit E2E test specification rather than a vague "output looks regular" criterion.
- Existing KD results support model-level signal; future E2E tests will add input-output behavioral guarantees.
- The golden-case table provides the minimum contract for an automated `scripts.validation.run_e2e_behavior_validation` implementation.

## Limitations
- This is a first-pass scorer-only E2E probe, not the full generator-to-scorer-to-structure pipeline.
- The thrombin and unrelated graphs are automatically selected from existing KD results; final validation should use curated sites.
- Passing E2E behavior tests would show testability and non-randomness, not clinical or wet-lab efficacy.
- Failing controls should be treated as model-risk evidence, not ignored.

## Review Checklist
- Add real target/site graph paths before executing E2E.
- Keep random controls length- and GC-matched.
- Report failed relations explicitly; do not hide exceptions as skipped tests.
- Review `golden_case_inference_results.csv` and `golden_case_score_plot.png` before making target-specific claims.
