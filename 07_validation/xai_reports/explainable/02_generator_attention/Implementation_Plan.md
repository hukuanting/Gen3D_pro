# Generator Attention Implementation Plan

## Biological Interpretation
Conditional generator 透過 protein site context 生成 DNA aptamer。Cross-attention heatmap 要回答的是：生成每個 DNA base 時，模型主要參考哪些 protein residues。合理的解釋應該集中在 binding interface、charged/polar residues、pocket-adjacent residues，並且不同生成序列之間有可重複的 residue importance pattern。

## Goal and Success Criteria
- 擷取 generator 在 inference 期間的 DNA-position x protein-residue cross-attention。
- 產生單一序列 heatmap、平均 heatmap、residue importance bar chart。
- 保留 generated sequences、residue labels、raw heatmaps，讓圖可以重畫與審核。
- 成功條件：heatmap row 數對應 DNA positions，column 數對應 residue labels，attention 可被歸一化並視覺化。

## Inputs and Outputs
- Inputs:
  - scorer checkpoint: `checkpoints/finetune_all_official_v6/best.pt`
  - generator checkpoint: project-specific generator checkpoint path
  - complex structure path
  - pure protein path
  - `site_index`: default 0
  - `n_sequences`: default 5
  - `target_length`: default 30
  - `seed`: default 42
- Outputs:
  - `explainable/02_generator_attention/heatmaps.npy`
  - `explainable/02_generator_attention/residue_labels.npy`
  - `explainable/02_generator_attention/sequences.txt`
  - `explainable/02_generator_attention/cross_attn_seq1.png`
  - `explainable/02_generator_attention/cross_attn_mean.png`
  - `explainable/02_generator_attention/cross_attn_residue_importance.png`

## Implementation Steps
1. Reuse `scripts/xai/run_generator_attn.py` with fixed seed and explicit output directory.
2. Build site graph from complex/pure structure inputs through the existing generator inference stack.
3. Register cross-attention hooks using `scripts/xai/generator_attn_extractor.py`.
4. Generate `n_sequences` DNA candidates while capturing attention maps.
5. Save raw heatmaps, residue labels, and generated sequences.
6. Reuse `scripts/xai/plot_generator_attn.py` to render figures from raw artifacts.

## Validation and Tests
- Verify `len(sequences.txt)` equals `n_sequences`.
- Verify each heatmap has shape `[generated_dna_length, residue_count]`.
- Verify `residue_labels.npy` length equals heatmap column count.
- Verify every heatmap row can be normalized to sum approximately 1.
- Verify top-attended residues are plausible binding-site residues or explicitly document when they are not.

## Failure Modes and Risks
- Hooks may miss the correct module if generator architecture changes.
- Attention is not proof of causal importance; it is a model-behavior visualization.
- Generated sequences may terminate early; plotting code must use actual sequence length.
- Structure preprocessing failures can make attention extraction fail before generation.

## Acceptance Criteria
- Raw artifacts and three figures are produced in `explainable/02_generator_attention/`.
- `cross_attn_mean.png` has labeled DNA position and protein residue axes.
- `cross_attn_residue_importance.png` ranks residues without missing labels.
- Re-running with same seed gives identical generated sequences or documented deterministic tolerance.

## Reproducible Commands
```powershell
python -m scripts.xai.run_generator_attn `
  --scorer_ckpt checkpoints/finetune_all_official_v6/best.pt `
  --generator_ckpt <GENERATOR_CHECKPOINT> `
  --complex_path <COMPLEX_STRUCTURE_PATH> `
  --pure_path <PURE_PROTEIN_PATH> `
  --n_sequences 5 `
  --site_index 0 `
  --target_length 30 `
  --seed 42 `
  --output_dir explainable/02_generator_attention `
  --device cuda

python -m scripts.xai.plot_generator_attn `
  --heatmaps explainable/02_generator_attention/heatmaps.npy `
  --residues explainable/02_generator_attention/residue_labels.npy `
  --sequences explainable/02_generator_attention/sequences.txt `
  --output_dir explainable/02_generator_attention
```
