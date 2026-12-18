# Publication XAI Panel Implementation Plan

## Biological Interpretation
Publication-level XAI panel 應該把不同層次的 evidence 串起來：scorer SHAP 說明 protein-site features 如何影響 compatibility，generator attention 說明生成 DNA 時參考哪些 residues，KD validation 說明 affinity prediction 是否有量化關係，DNA latent space 說明 sequence representation 是否具有結構化分布。

## Goal and Success Criteria
- 組成一張可用於 thesis、paper、oral defense 的 multi-panel figure。
- 圖版應避免只展示漂亮圖片；每個 panel 都要對應一個可驗證命題。
- 成功條件：panel layout 清楚、解析度足夠、caption 能解釋每個 panel 的 biological claim。

## Inputs and Outputs
- Inputs:
  - scorer SHAP bar or beeswarm figure
  - generator residue importance or mean attention heatmap
  - KD predicted-vs-actual or residual figure
  - DNA latent KD or main t-SNE figure
- Outputs:
  - `explainable/06_publication_xai_panel/figure_xai_panel.png`
  - `explainable/06_publication_xai_panel/figure_xai_panel_caption.md`
  - optional: `figure_xai_panel.pdf`

## Implementation Steps
1. Select one figure per evidence layer:
   - Scorer: `shap_bar_top15.png`
   - Generator: `cross_attn_residue_importance.png` or `cross_attn_mean.png`
   - KD: `kd_pred_vs_actual.png`
   - Latent: `dna_tsne3d_kd.png`
2. Use a 2x2 layout with consistent labels A-D.
3. Reuse `scripts/xai/assemble_panel.py` where possible; extend only if extra KD/latent panels are required.
4. Write a caption file that states the claim of each panel and the limitation of interpretability methods.
5. Export at 300 DPI minimum.

## Validation and Tests
- Verify all input figures exist before assembly.
- Verify final panel dimensions and DPI are publication-ready.
- Verify panel labels are not cropped.
- Verify caption references exactly the panels shown.
- Verify no panel implies causal proof from attention or SHAP alone.

## Failure Modes and Risks
- Combining figures from different runs can create inconsistent model/checkpoint evidence.
- SHAP and attention can be overinterpreted as causal biology.
- Figure readability may suffer if source plots have small labels.
- Existing `assemble_panel.py` currently targets scorer/generator XAI; KD/latent inclusion may require a small extension.

## Acceptance Criteria
- Final panel exists as PNG and is readable at normal presentation size.
- Caption file exists and describes A-D panels in order.
- All source figure paths are recorded in the caption or report.
- The panel makes a coherent trust-chain argument: feature attribution, generation attention, affinity validation, latent organization.

## Reproducible Commands
```powershell
# Existing scorer/generator panel path:
python -m scripts.xai.assemble_panel `
  --scorer_dir explainable/01_scorer_shap `
  --generator_dir explainable/02_generator_attention `
  --output explainable/06_publication_xai_panel/figure_xai_panel.png

# If KD and latent panels are added later, extend assemble_panel.py with:
# --kd_figure explainable/KD/figures/kd_pred_vs_actual.png
# --latent_figure explainable/DNA_latent/figures/dna_tsne3d_kd.png
```
