# XAI Master Document

本文件是本專案 XAI 工作的總索引。最新核心問題已調整為：

```text
條件式生成的 XAI 不是只解釋「分數為何高」，
而是要解釋「蛋白質表面的哪些結構/化學性質，
驅動 DNA 序列中每一個鹼基的選擇」。
```

## 1. Project Understanding

本專案是 structure-conditioned protein-DNA / protein-aptamer design system，主要包含兩個模型面向：

1. **Discriminative scorer**
   - Protein Tower：將 protein binding site graph 編碼為 site representation。
   - DNA Tower：將 aptamer sequence 編碼為 sequence representation。
   - Compatibility head：預測 protein-site / DNA pair 的相容性。
   - Kd head：學習 Kd-related affinity signal。

2. **Conditional generator**
   - 使用 frozen Protein Tower / site encoder 產生 site embedding。
   - Generator 透過 cross-attention 讀取 site embedding。
   - 自回歸逐位產生 DNA token。

核心因果鏈：

```text
protein site graph
  -> Protein Tower / site encoder
  -> site embedding
  -> cross-attention
  -> DNA token generation
  -> candidate aptamer sequence
```

## 2. Main Reports

- `XAI/Project_Understanding_Report.md`
- `XAI/XAI_Analysis_Plan.md`
- `XAI/Integrated_XAI_Result_Report.md`
- `講稿.md`

## 3. Implemented XAI Scripts

| Script | Purpose | Main output |
|---|---|---|
| `XAI/advanced_xai_analysis.py` | 整合 latent space、Kd、feature attribution、attention、uncertainty、property correlation | `XAI/outputs/advanced_xai_analysis/` |
| `XAI/gradient_attribution.py` | saliency、Integrated Gradients、expected gradients | `XAI/outputs/gradient_attribution_smoke/` |
| `XAI/residue_level_xai.py` | residue-level IG、occlusion、counterfactual scan | `XAI/outputs/residue_level_xai_smoke/` |
| `XAI/all_site_xai_annotator.py` | 將 residue-level XAI annotation 加到 ranked candidate table | `XAI/outputs/all_site_xai_annotator_smoke/` |
| `XAI/conditional_generation_xai.py` | 依 DNA 位置與 A/C/G/T 分析 generator cross-attention | `XAI/outputs/conditional_generation_xai/` |

## 4. Current Key Results

| Analysis | Key result | Interpretation |
|---|---|---|
| Kd behavior | Pearson 0.551, Spearman 0.563 vs log10(Kd) | 模型具有中等 affinity-ranking signal |
| Feature attribution | Surface Exposure、Charge、B-factor、AA_ARG、Density 最重要 | scorer 使用具生物意義的表面化學/幾何特徵 |
| Embedding modality | joint_emb KNN Spearman 0.480，優於 site_emb/dna_emb | affinity 是 protein-DNA joint property |
| Uncertainty proxy | local dispersion vs residual Spearman 0.309 | embedding neighborhood 可作為 empirical uncertainty proxy |
| Sequence properties | sequence length vs kd_pred_raw Spearman 0.433 | 需控制 sequence-prior / length / GC shortcut |
| Attention contact enrichment | D_S1 0.898x, D_S2 0.962x，皆不顯著 | attention 是 broad conditioning，不是 contact proof |
| Conditional generation XAI | 平均 attention entropy 0.995，G 為 strongest base-type signal | generator 有讀取 protein context，但目前 base-specific differentiation 不強 |
| Residue-level XAI | top residues: B:48, B:46, R59, R58, B:47 | scorer 可產生 hotspot hypotheses |

## 5. Conditional Generation XAI

新增分析：

```bash
python XAI/conditional_generation_xai.py
```

輸出：

```text
XAI/outputs/conditional_generation_xai/
  figures/base_type_attention_profiles.png
  figures/per_base_top_attention.png
  figures/conditioning_entropy_by_position.png
  tables/per_position_generation_explanation.csv
  tables/base_type_attention_profiles.csv
  tables/base_type_top_residues.csv
  summary.json
```

它回答：

1. 每個 DNA 位置最注意哪些 protein residues？
2. 產生 A/C/G/T 時，attention profile 是否不同？
3. 哪些 DNA 位置的 protein conditioning 最集中？
4. G/T-rich bias 比較可能來自 protein conditioning 還是 DNA prior？

重要限制：

```text
Cross-attention 是 information routing，不是 causal proof。
若要證明某個殘基驅動某個鹼基，需要 residue ablation 或 null embedding intervention。
```

## 6. Interpretation Rules

1. **Attention is not causality**
   - Attention 可以顯示 generator 讀取哪些 protein context。
   - 不能直接宣稱 attention peak 是真實接觸殘基。

2. **Scorer XAI and generator XAI are different**
   - Scorer XAI 解釋為什麼候選序列被評為好。
   - Generator XAI 解釋為什麼某個 DNA token 被選出。

3. **GNNExplainer is not primary evidence here**
   - Protein Tower 是 custom EGNN，不是標準 PyG MessagePassing stack。
   - 因此以 IG、saliency、occlusion、counterfactual 作為主要 residue-level evidence。

4. **Counterfactual residue swap is hypothesis generation**
   - 它沒有重建 side-chain geometry 或 protein structural relaxation。
   - 適合提出突變假說，不等同 wet-lab mutation free energy。

5. **Kd prediction is affinity-informative, not absolute measurement**
   - Kd label 可能受 assay、buffer、temperature、target preparation 影響。
   - 目前適合主張 ranking / correlation signal，不適合主張精準取代實驗 Kd。

## 7. Next Critical Analyses

| Priority | Analysis | Why |
|---:|---|---|
| 1 | Generator residue ablation | 證明某殘基是否影響第 i 個 DNA token probability |
| 2 | Conditioned vs null embedding generation | 分離 protein conditioning 與 DNA LM prior |
| 3 | Site embedding probing | 驗證 embedding 是否保留 charge、SASA、curvature 等性質 |
| 4 | DPO before/after generation distribution | 看 DPO 是否強化 G/T-rich 或其他 motif bias |
| 5 | Token-level DPO log-ratio | 定位 DPO 對哪些 DNA 位置施加偏好 |
| 6 | Property-aware base attention | 分析 A/C/G/T 是否偏好不同 protein chemical properties |

## 8. Recommended Thesis / Oral Defense Figures

1. `XAI/outputs/conditional_generation_xai/figures/base_type_attention_profiles.png`
2. `XAI/outputs/conditional_generation_xai/figures/per_base_top_attention.png`
3. `XAI/outputs/conditional_generation_xai/figures/conditioning_entropy_by_position.png`
4. `XAI/outputs/advanced_xai_analysis/figures/feature_attribution_grouped.png`
5. `XAI/outputs/advanced_xai_analysis/figures/kd_calibration_reliability.png`
6. `XAI/outputs/advanced_xai_analysis/figures/embedding_modality_comparison.png`
7. `XAI/outputs/residue_level_xai_smoke/figures/top_residues_integrated_gradients.png`
8. `XAI/outputs/residue_level_xai_smoke/figures/top_residues_occlusion.png`
9. `XAI/outputs/residue_level_xai_smoke/figures/counterfactual_residue_swap_heatmap.png`

