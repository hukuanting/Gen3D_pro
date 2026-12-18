# Section 4.1 Generation Model Assets

Generated from tracked training artifacts in `checkpoints/`.
The numbers are read from `history.csv` and `best_metrics.json`; no synthetic metrics are inserted.

## Files

- `figures/res_fig_4_1_training_overview.png`: combined overview for Section 4.1.
- `figures/res_fig_4_1a_lm_pretraining.png`: LM pretraining curves.
- `figures/res_fig_4_1b_conditional_generator.png`: conditional generator curves.
- `figures/res_fig_4_1c_diffusion_generator.png`: diffusion generator curves.
- `figures/res_fig_4_1d_dpo_refinement.png`: DPO refinement curves.
- `figures/res_fig_4_1e_scorer_finetune.png`: scorer finetuning curves.
- `tables/training_summary.csv`: machine-readable summary.
- `tables/training_summary_table.tex`: LaTeX table only.
- `latex/section_4_1_insert.tex`: ready-to-paste LaTeX block.

## Sources

- DNA/aptamer LM pretraining: `checkpoints\generator_lm_official_v3` (epochs=120, best_epoch=119, best_val_loss=1.4292)
- Protein-conditioned generator: `checkpoints\generator_conditional_official_v3` (epochs=73, best_epoch=72, best_val_loss=1.0657)
- Diffusion generator: `checkpoints\generator_diffusion_official_v1` (epochs=36, best_epoch=18, best_val_loss=0.5904)
- DPO preference refinement: `checkpoints\generator_dpo_official_v4` (epochs=6, best_epoch=1, best_val_loss=0.9035)
- Scorer finetuning: `checkpoints\finetune_all_official_v6` (epochs=57, best_epoch=44, best_val_loss=1.7341)

## Rebuild

```powershell
python scripts\validation\build_thesis_4_1_assets.py
```

Interpretation note: LM and conditional generator stages are better discussed with loss/perplexity and scorer compatibility, diffusion uses token accuracy, and scorer finetuning uses pair accuracy plus Kd correlation.
