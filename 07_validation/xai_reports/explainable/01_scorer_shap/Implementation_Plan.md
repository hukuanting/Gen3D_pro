# Scorer SHAP Implementation Plan

## Biological Interpretation
Discriminative scorer 的任務是判斷 protein binding site 與 DNA aptamer 是否具有相容性。SHAP / fallback attribution 要回答的是：模型在給出 compatibility score 時，主要依賴哪些 protein-site 結構與物化特徵，而這些特徵是否符合 binding interface 的生物直覺，例如 charge、SASA、contact geometry、hydrophobicity 與 hydrogen-bond potential。

## Goal and Success Criteria
- 產生 scorer 的 global feature attribution 與少量 local example explanation。
- 輸出至少包含 SHAP values、測試樣本 row metadata、x_lock feature matrix、method record、summary/bar/waterfall/dependence figures。
- 若 SHAP 套件不可用或執行失敗，必須使用現有 expected-gradients fallback，並在 `shap_method.txt` 中明確記錄。
- 成功條件：所有輸出檔存在、shape 與 test sample 數一致、top features 可對應到已知 x_lock feature names。

## Inputs and Outputs
- Inputs:
  - scorer checkpoint: `checkpoints/finetune_all_official_v6/best.pt`
  - dataset root: 含 `metadata.parquet` 與 graph files 的 finetune dataset directory
  - `n_background`: default 50
  - `n_test`: default 100
  - `nsamples`: default 32
- Outputs:
  - `explainable/01_scorer_shap/shap_values.npy`
  - `explainable/01_scorer_shap/test_xlocks.npy`
  - `explainable/01_scorer_shap/test_rows.csv`
  - `explainable/01_scorer_shap/shap_method.txt`
  - `explainable/01_scorer_shap/shap_summary_beeswarm.png`
  - `explainable/01_scorer_shap/shap_bar_top15.png`
  - `explainable/01_scorer_shap/shap_waterfall_high_score.png`
  - `explainable/01_scorer_shap/shap_waterfall_low_score.png`
  - `explainable/01_scorer_shap/shap_dependence_top2.png`

## Implementation Steps
1. Reuse `scripts/xai/run_scorer_shap.py` to load the dual-tower checkpoint and build the SHAP-compatible scorer wrapper.
2. Select deterministic background/test rows from the dataset with a fixed seed.
3. Run SHAP GradientExplainer when available; otherwise run the existing fallback attribution path.
4. Save raw attribution artifacts to `explainable/01_scorer_shap/`.
5. Reuse `scripts/xai/plot_scorer_shap.py` to generate publication-ready figures from saved `.npy` inputs.
6. Add a short `README.md` only if later needed; for v1, `Implementation_Plan.md` plus artifacts are sufficient.

## Validation and Tests
- Verify `shap_values.npy` row count equals `test_xlocks.npy` row count.
- Verify feature dimension matches x_lock dimension used by the scorer wrapper.
- Verify `test_rows.csv` has enough metadata to trace each example back to dataset row and graph path.
- Verify plots are non-empty PNGs and use the same output directory.
- Compare top SHAP features against expected biological feature classes; flag results dominated by non-biological leakage-like features.

## Failure Modes and Risks
- SHAP may fail because of CUDA memory, unsupported operation, or package absence; fallback must be recorded.
- Attributions explain model behavior, not causal biology.
- Global SHAP may hide target-specific effects; future extension should stratify by target family or thrombin subset.
- If background/test samples are not deterministic, figures will drift between runs.

## Acceptance Criteria
- Command completes without uncaught exception.
- All raw attribution files and five expected figures exist.
- `shap_method.txt` contains either `shap` or a fallback method name.
- Top-15 feature bar plot is visually interpretable and has no missing labels.
- A reviewer can reproduce the same outputs with the command below.

## Reproducible Commands
```powershell
python -m scripts.xai.run_scorer_shap `
  --checkpoint checkpoints/finetune_all_official_v6/best.pt `
  --dataset_path data/finetune/finetune_feature_dataset_per_site `
  --n_background 50 `
  --n_test 100 `
  --nsamples 32 `
  --output_dir explainable/01_scorer_shap `
  --device cuda

python -m scripts.xai.plot_scorer_shap `
  --shap_values explainable/01_scorer_shap/shap_values.npy `
  --test_xlocks explainable/01_scorer_shap/test_xlocks.npy `
  --output_dir explainable/01_scorer_shap
```
