# KD Validation Implementation Plan

## Biological Interpretation
KD 是 aptamer-target binding affinity 的核心 readout。模型若有生物可驗證性，predicted KD 應與 experimental KD 在 log scale 上有正相關，並且應優於 random initialization 與 shuffled DNA baseline。若 shuffled DNA 表現接近真實 DNA，代表 protein/site tower 可能主導預測，DNA-specific signal 需要額外量化。

## Goal and Success Criteria
- 產生 KD actual-vs-predicted、joint embedding、per-target distribution、residual analysis。
- 明確比較 trained model、shuffled DNA baseline、random model baseline。
- 報告 Pearson、Spearman、MAE 或 residual distribution。
- 成功條件：trained model 在主要指標上優於 random baseline，且 DNA shuffle drop 被量化而非口頭宣稱。

## Inputs and Outputs
- Inputs:
  - scorer checkpoint: `checkpoints/finetune_all_official_v6/best.pt`
  - metadata CSV: `data/finetune/finetune_feature_dataset_per_site/metadata.csv`
  - graph directory: `data/finetune/finetune_feature_dataset_per_site/graphs`
  - fixed seed for shuffled DNA and random model
- Outputs:
  - `explainable/KD/tables/kd_results.csv`
  - `explainable/KD/figures/kd_pred_vs_actual.png`
  - `explainable/KD/figures/kd_joint_tsne.png`
  - `explainable/KD/figures/kd_joint_umap.png`
  - `explainable/KD/figures/kd_per_target_box.png`
  - `explainable/KD/figures/kd_residuals.png`
  - optional: `explainable/KD/walkthrough.md`

## Implementation Steps
1. Reuse `explainable/KD/visualize_kd.py`.
2. Load model checkpoint and valid KD rows.
3. Predict KD or KD-normalized output for real DNA.
4. Generate shuffled DNA baseline with length and nucleotide composition preserved when possible.
5. Generate random model baseline with identical architecture but random initialization.
6. Compute metrics on log-transformed KD.
7. Save full result table including target, sequence, true KD, predicted KD, baseline predictions, residuals, and embeddings.
8. Render all KD validation figures.

## Validation and Tests
- Verify all metric calculations use the same row subset across trained and baseline models.
- Verify shuffled baseline preserves sequence length for every row.
- Verify random baseline uses no trained checkpoint weights.
- Verify `kd_results.csv` contains enough columns to recompute all figures.
- Verify per-target plots only include targets with enough samples or document filtering threshold.

## Failure Modes and Risks
- KD labels may mix assay conditions; correlation should be interpreted as noisy biological signal.
- Dataset leakage can inflate performance if same aptamer-target pairs appear across splits.
- Strong protein-side prior may make shuffled DNA baseline deceptively high.
- Linear correlation can hide target-specific failure; residual plots and per-target boxplots are required.

## Acceptance Criteria
- All five expected figures and `kd_results.csv` are produced.
- Metrics table or figure labels include trained, shuffled DNA, and random baseline values.
- Trained model outperforms random baseline on Pearson or Spearman correlation.
- Any small gap between real DNA and shuffled DNA is explicitly reported as a limitation.

## Reproducible Commands
```powershell
python -m explainable.KD.visualize_kd
```
