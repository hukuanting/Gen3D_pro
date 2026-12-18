# DNA Latent Space Implementation Plan

## Biological Interpretation
DNA encoder latent space 應該反映 aptamer sequence 的 learned representation。若模型學到有意義的序列訊號，thrombin aptamers、其他 target aptamers、random/shuffled sequences 在 latent projection 中不應完全混成隨機雜訊；KD 標示也應能呈現 thrombin subset 中親和力差異。

## Goal and Success Criteria
- 產生 DNA encoder embedding table 與 t-SNE 3D figures。
- `dna_tsne3d_kd.png` 中只用兩類標籤：星星為 thrombin、灰色圓點為 other target。
- KD scale 僅用於 thrombin 星星，低 KD 用冷色，高 KD 用暖色，中間不經過白色。
- 成功條件：figures、tables、summary 都可重跑產生，且 cache 不改變結果語義。

## Inputs and Outputs
- Inputs:
  - scorer checkpoint: `checkpoints/finetune_all_official_v6/best.pt`
  - metadata CSV: `data/finetune/finetune_feature_dataset_per_site/metadata.csv`
  - graph directory: `data/finetune/finetune_feature_dataset_per_site/graphs`
  - fixed seed: 42
- Outputs:
  - `explainable/DNA_latent/figures/dna_tsne3d_main.png`
  - `explainable/DNA_latent/figures/dna_tsne3d_multiview.png`
  - `explainable/DNA_latent/figures/dna_tsne3d_kd.png`
  - `explainable/DNA_latent/tables/dna_tsne3d_embeddings.csv`
  - `explainable/DNA_latent/summary.json`

## Implementation Steps
1. Reuse `explainable/DNA_latent/visualize_dna_latent_space.py`.
2. Load metadata and filter to valid DNA sequences with finite or traceable KD where available.
3. Encode DNA sequences through the checkpoint's DNA tower.
4. Cache embeddings under `.cache/` with a deterministic key tied to input data and checkpoint.
5. Run t-SNE 3D with fixed random seed and configured perplexity.
6. Generate main, multiview, and KD-specific figures.
7. Write summary JSON with sample counts, thrombin count, output files, and config.

## Validation and Tests
- Verify embedding table row count equals filtered metadata row count.
- Verify `is_thrombin` count is non-zero.
- Verify `dna_tsne3d_kd.png` uses grey circles for all non-thrombin points.
- Verify only thrombin points are colored by KD.
- Verify KD colorbar maps lower log10(KD) to cold colors and higher log10(KD) to warm colors.

## Failure Modes and Risks
- t-SNE is a visualization, not a quantitative proof of clustering.
- Cache may become stale if checkpoint or metadata changes without cache-key update.
- Thrombin string matching may miss synonyms or include unintended target labels.
- KD missing values in thrombin subset must be shown as neutral stars or excluded with explicit count.

## Acceptance Criteria
- Script completes and saves all expected figures and table.
- `summary.json` records counts and generated file names.
- KD figure legend contains only `Thrombin` and `Other target`.
- Figure is publication-readable at 300 DPI.

## Reproducible Commands
```powershell
python -m explainable.DNA_latent.visualize_dna_latent_space
```
