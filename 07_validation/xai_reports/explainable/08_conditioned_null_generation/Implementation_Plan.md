# Conditioned vs Null-Site Generation Implementation Plan

## Goal
Test whether the generator uses protein-site conditioning by comparing generated DNA from the real site embedding against generated DNA from a zero/null embedding.

## Method
- Load a generator checkpoint and scorer checkpoint.
- Encode one protein-site graph with the scorer protein tower.
- Generate paired samples under two conditions:
  - `conditioned`: real `site_emb` and `site_mask`
  - `null`: all-zero `site_emb` with the same mask shape
- Compare global base frequencies, per-position token probability shifts, KL divergence, GC fraction, diversity, and optional scorer compatibility.

## Outputs
- `tables/generated_sequences.csv`
- `tables/base_frequency_comparison.csv`
- `tables/per_position_token_probability.csv`
- `tables/per_position_kl.csv`
- `figures/base_frequency_comparison.png`
- `figures/per_position_kl.png`
- `figures/token_probability_shift.png`
- `summary.json`
- `Task_Report.md`

## Reproducible Command
```powershell
python XAI\explainable\08_conditioned_null_generation\conditioned_null_generation.py `
  --generator_ckpt checkpoints\generator_conditional_official_v3\best.pt `
  --scorer_ckpt checkpoints\finetune_all_official_v6\best.pt `
  --target_query Thrombin `
  --n_sequences 64 `
  --target_length 30 `
  --device cuda
```

## Acceptance Criteria
- The script can run with an explicit graph path or auto-resolve one from KD validation outputs.
- The null arm preserves tensor shape, so changes isolate the information content of the site embedding rather than model code paths.
- Reports distinguish distribution shift evidence from causal residue-level evidence.
