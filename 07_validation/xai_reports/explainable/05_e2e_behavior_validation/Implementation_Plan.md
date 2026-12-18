# E2E Behavior Validation Implementation Plan

## Biological Interpretation
E2E behavior validation 的目標不是證明模型完全正確，而是證明整條 pipeline 的 input-output relation 具有可重現、非隨機、且符合生物預期的規律。對 aptamer 模型而言，合理行為包括 known binder 高於 random negative、motif destruction 降低 score、target swap 降低 specificity、低 KD 樣本排名高於高 KD 樣本。

## Goal and Success Criteria
- 建立一套可自動執行的 black-box / grey-box E2E behavior tests。
- 測試完整 pipeline：input preparation、feature loading/building、model inference、ranking/KD output、report generation。
- 使用 deterministic、positive/negative、metamorphic、leakage-control 四類測試。
- 成功條件：每個測試都有明確 pass/fail threshold，而不是只靠人工看圖。

## Inputs and Outputs
- Inputs:
  - fixed scorer checkpoint
  - small golden case table with known thrombin aptamers, unrelated aptamers, random DNA, shuffled DNA, and motif-mutated DNA
  - target protein/site graph references
  - fixed seed and config snapshot
- Outputs:
  - `explainable/05_e2e_behavior_validation/e2e_metrics.csv`
  - `explainable/05_e2e_behavior_validation/e2e_report.md`
  - `explainable/05_e2e_behavior_validation/pass_fail_summary.json`
  - optional figures: positive-vs-negative score plot, mutation effect plot, target-swap matrix

## Implementation Steps
1. Define golden cases with columns: `case_id`, `target_id`, `target_name`, `sequence`, `case_type`, `expected_relation_group`, `kd_nm_optional`.
2. Add deterministic inference wrapper that runs the same checkpoint/config twice and compares outputs.
3. Add positive-vs-negative test: known thrombin aptamers should score above random DNA controls for thrombin.
4. Add shuffled-DNA metamorphic test: shuffled version should not systematically outperform original binder.
5. Add motif-mutation test: G-rich / known binding motif destruction should reduce score or affinity rank.
6. Add target-swap test: thrombin aptamer should score higher against thrombin than unrelated target sites.
7. Add KD rank test when KD labels are available: lower KD should rank as stronger affinity than higher KD within comparable target group.
8. Add leakage controls: same-length random DNA and GC-matched random DNA.
9. Write report with metrics, thresholds, failed cases, and biological interpretation.

## Validation and Tests
- Determinism: same input and seed must produce identical outputs or numeric difference below `1e-6`.
- Positive-negative separation: known positives median score must exceed random negatives median score.
- Mutation effect: motif-mutated sequence score should be lower than original in most paired cases.
- Target specificity: correct target score should exceed unrelated target score in most paired cases.
- KD monotonicity: Spearman correlation between predicted affinity and `-log10(KD)` should be positive on labeled comparable cases.
- Leakage control: same-length or GC-matched random controls must not match known-positive performance.

## Failure Modes and Risks
- Some known aptamers may bind through structure not captured by simple motif mutation.
- Small golden set can make thresholds unstable; report confidence intervals when sample size grows.
- If features are precomputed, E2E may miss upstream structure-processing failures unless a full-build mode is added.
- Passing E2E behavior tests means model is testable and non-random; it does not prove wet-lab efficacy.

## Acceptance Criteria
- Report clearly states pass/fail for every relation.
- Failed cases are listed with input IDs and observed scores.
- Metrics can be regenerated from saved CSV without rerunning the model.
- The final summary distinguishes pipeline validity, model behavior validity, and biological validation.

## Reproducible Commands
```powershell
# Proposed v1 command after implementation:
python -m scripts.validation.run_e2e_behavior_validation `
  --checkpoint checkpoints/finetune_all_official_v6/best.pt `
  --golden_cases explainable/05_e2e_behavior_validation/golden_cases.csv `
  --output_dir explainable/05_e2e_behavior_validation `
  --seed 42 `
  --device cuda
```
