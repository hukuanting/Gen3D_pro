# XAI / Explainable 整合總整理

本 README 整合 `explainable/` 與 `07_validation/xai_reports/` 兩套由不同工程師產出的可解釋性資料。目標是把現有的圖、表、程式、報告、分析邏輯與口試可用說法整理成一份可以直接閱讀、展示、追蹤產物來源的圖文版總覽。

核心結論先講清楚：目前的證據支持「模型不是完全黑箱」，因為 scorer 使用了 surface exposure、charge、B-factor、arginine、density、SASA、aromaticity 等具生物物理意義的 protein-site features；Kd output 與 experimental `log10(Kd)` 有中度相關；embedding 內部有 affinity-related neighborhood structure；residue-level XAI 能提出 model-predicted hotspot hypotheses；generator cross-attention 顯示模型有讀取 protein-site context。  

但同時也必須保守：attention 目前比較像 broad protein-site conditioning，不能直接宣稱是 contact map 或 causal residue proof；E2E golden controls 顯示模型有非隨機行為，也揭露 shuffled、GC-rich、unrelated-site false-positive risk；counterfactual residue swap 是模型假說，不等於 wet-lab mutation free energy。

---

## 1. 兩個資料夾的定位

| Folder | 主要定位 | 風格 | 代表文件 |
|---|---|---|---|
| `explainable/` | 任務式 explainability evidence chain | 口試、任務報告、圖表整理、手動解釋較完整 | `Explainability_Task_Index.md`, `Ultimate_Oral_Defense_Script_Explainability.md` |
| `07_validation/xai_reports/` | pipeline 式 XAI 分析 | 腳本化、自動輸出 advanced/residue/conditional reports | `XAI.md`, `Integrated_XAI_Result_Report.md`, `outputs/*/*Report.md` |

整合後可以把兩邊視為同一條證據鏈：

```text
protein site graph
  -> Protein Tower / site encoder
  -> site embedding
  -> scorer attribution / Kd behavior / embedding diagnostics
  -> generator cross-attention
  -> token-by-token DNA generation
  -> candidate aptamer sequence
  -> residue-level intervention / E2E behavior controls
```

---

## 2. 模型與 XAI 問題重定義

本專案不是單純問「模型為什麼給高分」，而是更精確地問：

```text
蛋白質表面的哪些結構、化學、幾何與可及性訊號，
會影響 scorer 的 compatibility / Kd-related output，
並透過 generator conditioning 影響 DNA aptamer token 的選擇？
```

因此 XAI 不能只看一張 SHAP 圖，也不能只看 generator attention。較合理的證據鏈應包含三層：

| 層級 | 問題 | 主要產物 |
|---|---|---|
| Feature level | scorer 是否依賴可解釋 protein-site features？ | SHAP / expected gradients / rule-based validation |
| Representation level | embedding 是否保留 target、sequence、Kd 或 interaction signal？ | DNA latent space、site/dna/joint embedding KNN、PCA/t-SNE/UMAP |
| Behavior level | controlled input perturbation 是否造成合理 output change？ | E2E golden cases、occlusion、counterfactual residue scan |

---

## 3. 最重要的量化結果

| 分析 | 數值 / 結果 | 解讀 |
|---|---:|---|
| Kd validation rows | 717 | 有效 Kd-labeled samples |
| Targets represented | 224 | 不是只有 thrombin |
| `kd_pred_raw` vs `log10(Kd)` Pearson | 0.5507 | 中度線性 affinity signal |
| `kd_pred_raw` vs `log10(Kd)` Spearman | 0.5632 | 中度 ranking signal |
| Advanced latent samples | 958 | DNA latent analysis 樣本數 |
| Advanced latent clusters | 6 | t-SNE/K-means diagnostic |
| Advanced latent silhouette | 0.295 | 有一定 cluster structure，但非強分群 |
| Advanced best embedding modality | `joint_emb` | advanced pipeline 中 joint embedding KNN Spearman 最佳 |
| `joint_emb` KNN Spearman | 0.480 | protein-DNA joint representation 有 affinity neighborhood |
| `joint_emb` uncertainty proxy vs residual Spearman | 0.309 | local Kd dispersion 可作 empirical uncertainty proxy |
| Explainable embedding diagnostics best modality | `dna_emb` | 任務式 KD diagnostics 中 DNA embedding KD locality 最強 |
| `dna_emb` KNN Spearman | 0.805 | 強 representation signal，但需 leakage / family-bias control |
| Conditional generation sequences | 5 | generator attention artifact-level analysis |
| Conditional generation positions | 150 | 逐 DNA position 分析 |
| Conditional generation residues | 19 | protein residues in attention artifact |
| Mean attention entropy | 0.995 | attention 偏廣，不適合直接當 contact proof |
| Strongest base-type signal | G | G 的 base-type attention signal 最強 |
| Contact enrichment D_S1 | 0.898x, p=0.8663 | 無顯著 contact attention enrichment |
| Contact enrichment D_S2 | 0.962x, p=0.5950 | 無顯著 contact attention enrichment |
| Residue-level baseline compatibility | 5.9257 | residue-level smoke example |
| Residue-level baseline Kd proxy | 0.3434 | same pair 的 Kd proxy |
| Largest occlusion drop | 0.0966 | 遮蔽 residue 對 score 的最大下降 |
| Best counterfactual gain | 0.1771 | one-hot residue identity swap 的最大模型增益 |

---

## 4. 主要證據鏈總覽圖

這三張是 `explainable/06_publication_xai_panel/` 中最適合放入口試或總覽簡報的 panel。

![Ultimate oral defense explainability panel](explainable/06_publication_xai_panel/figure_ultimate_oral_defense_explainability_panel.png)

![XAI trust chain panel](explainable/06_publication_xai_panel/figure_xai_trust_chain_panel.png)

![Model behavior diagnostics panel](explainable/06_publication_xai_panel/figure_model_behavior_diagnostics_panel.png)

解讀方式：

1. `figure_ultimate_oral_defense_explainability_panel.png` 是 3x3 總覽，適合作為第一張總圖。
2. `figure_xai_trust_chain_panel.png` 強調 feature attribution、generator attention、Kd、latent space 的 trust chain。
3. `figure_model_behavior_diagnostics_panel.png` 用來誠實呈現模型限制與 behavior controls。

---

## 5. Scorer SHAP / Feature Attribution

### 5.1 問題

Scorer 的任務是判斷 protein site 與 DNA aptamer 是否相容，並輸出 compatibility / Kd-related signal。SHAP 與 gradient attribution 要回答：

```text
模型在給出 compatibility score 時，
主要依賴哪些 protein-site x_lock features？
這些 features 是否符合 nucleic-acid binding surface 的生物直覺？
```

### 5.2 主要結果

| Rank | Feature | Mean absolute attribution |
|---:|---|---:|
| 1 | Surface Exposure | 0.9160 |
| 2 | Charge | 0.5304 |
| 3 | B-factor / B-factor norm | 0.4616 |
| 4 | AA_ARG | 0.2104 |
| 5 | Density | 0.1474 |
| 6 | AA_ALA | 0.1103 |
| 7 | AA_HIS | 0.0975 |
| 8 | Aromaticity | 0.0961 |
| 9 | AA_LEU | 0.0801 |
| 10 | AA_PHE | 0.0740 |

### 5.3 圖與解釋

![SHAP top features](explainable/01_scorer_shap/shap_bar_top15.png)

Bar plot 告訴我們哪些 x_lock features 的平均絕對影響最大。Surface exposure 第一名很合理，因為 aptamer 無法接觸深埋於蛋白質核心的 residue；charge 和 arginine 重要也符合 DNA phosphate backbone 與正電 residues 的 electrostatic interaction。

![SHAP beeswarm](explainable/01_scorer_shap/shap_summary_beeswarm.png)

Beeswarm 補足 bar plot：它不只顯示 feature importance，也顯示每個樣本 feature value 高低與 SHAP direction。這可以用來判斷 feature 對 score 的推動方向是否穩定。

![SHAP beeswarm publication](explainable/01_scorer_shap/shap_summary_beeswarm_publication.png)

這是較適合報告或出版版面的 beeswarm。

![SHAP dependence top2](explainable/01_scorer_shap/shap_dependence_top2.png)

Dependence plot 用來檢查 top features 是否呈現單調或分段式影響。

![SHAP waterfall high score](explainable/01_scorer_shap/shap_waterfall_high_score.png)

![SHAP waterfall low score](explainable/01_scorer_shap/shap_waterfall_low_score.png)

Waterfall plot 用於單一樣本層級的解釋：哪些 features 把 high-score sample 往高分推、哪些 features 把 low-score sample 往低分推。

### 5.4 限制

SHAP 是 model-behavior explanation，不是 causal proof。它可以說 scorer output 對某些 features 敏感，但不能直接等於真實 binding mechanism。更強證據需要 occlusion、counterfactual mutation、residue masking 或 wet-lab validation。

---

## 6. Gradient Attribution

`07_validation/xai_reports/gradient_attribution.py` 比較三種 gradient-based scorer attribution：

| 方法 | 意義 |
|---|---|
| Vanilla saliency | compatibility logit 對 mean x_lock site features 的 local gradient |
| Integrated Gradients | 從 background mean feature vector 到 sample 的 path integral |
| Expected Gradients | randomized baseline variant，近似 SHAP-style gradient attribution |

![Saliency top features](07_validation/xai_reports/outputs/gradient_attribution_smoke/saliency_top_features.png)

![Integrated gradients top features](07_validation/xai_reports/outputs/gradient_attribution_smoke/integrated_gradients_top_features.png)

![Expected gradients top features](07_validation/xai_reports/outputs/gradient_attribution_smoke/expected_gradients_top_features.png)

解讀方式：若三種方法反覆指出相似的 protein-site chemistry / geometry features，代表 attribution 較穩定；若方法間差異很大，應轉向 perturbation 或 occlusion 進一步驗證。

---

## 7. Generator Cross-Attention 與 Contact-Aware Attention

### 7.1 問題

Generator XAI 的問題不是「候選序列為什麼高分」，而是：

```text
產生 DNA 第 i 個 base 時，
generator 是否讀取 protein-site context？
不同 base type 是否對不同 protein residues 有不同 attention profile？
```

### 7.2 一般 cross-attention 結果

| Rank | Residue | Mean attention |
|---:|---|---:|
| 1 | R12 | 0.0673 |
| 2 | R11 | 0.0634 |
| 3 | R19 | 0.0607 |
| 4 | R4 | 0.0605 |
| 5 | R5 | 0.0596 |
| 6 | R9 | 0.0541 |
| 7 | R1 | 0.0531 |
| 8 | R3 | 0.0530 |
| 9 | R13 | 0.0527 |
| 10 | R16 | 0.0526 |

![Cross attention seq1](explainable/02_generator_attention/cross_attn_seq1.png)

![Cross attention mean](explainable/02_generator_attention/cross_attn_mean.png)

![Cross attention residue importance](explainable/02_generator_attention/cross_attn_residue_importance.png)

這些圖支持 generator 不是完全忽略 protein context，但只能說明 information routing，不能直接說明 biological contact causality。

### 7.3 Contact-aware attention 結果

| Site | Site nodes | Contact nodes | Contact mean | Non-contact mean | Enrichment | Permutation p-value |
|---|---:|---:|---:|---:|---:|---:|
| D_S1 | 85 | 28 | 0.0109 | 0.0122 | 0.90x | 0.8663 |
| D_S2 | 13 | 2 | 0.0745 | 0.0774 | 0.96x | 0.5950 |

![All-site contact attention summary](explainable/02_generator_attention/contact_aware/all_sites_contact_attention_summary.png)

![Contact-aware heatmap](explainable/02_generator_attention/contact_aware/contact_aware_cross_attention_heatmap.png)

![Contact-aware bar](explainable/02_generator_attention/contact_aware/contact_aware_cross_attention_bar.png)

![D_S1 contact-aware heatmap](explainable/02_generator_attention/contact_aware/D_S1/contact_aware_cross_attention_heatmap.png)

![D_S1 contact-aware bar](explainable/02_generator_attention/contact_aware/D_S1/contact_aware_cross_attention_bar.png)

![D_S2 contact-aware heatmap](explainable/02_generator_attention/contact_aware/D_S2/contact_aware_cross_attention_heatmap.png)

![D_S2 contact-aware bar](explainable/02_generator_attention/contact_aware/D_S2/contact_aware_cross_attention_bar.png)

### 7.4 解讀重點

Contact-aware analysis 是一個重要的 negative / mixed result：D_S1 與 D_S2 都沒有顯著 contact enrichment。這不代表 generator 沒有使用 protein context，而是代表目前的 attention 不能被解讀為 direct contact detector。比較準確的說法是：

```text
Generator cross-attention 顯示 broad protein-site conditioning，
但目前沒有足夠證據宣稱 attention peak 等於 contact residue 或 causal driver。
```

---

## 8. Conditional Generation XAI

`07_validation/xai_reports/conditional_generation_xai.py` 是 `07_validation/xai_reports/` 中補強 generator 解釋的 pipeline。它讀取既有 cross-attention artifacts，依 DNA position 與 base type A/C/G/T 分組。

### 8.1 Summary

| Item | Value |
|---|---:|
| Generated sequences | 5 |
| Analyzed DNA positions | 150 |
| Protein residues | 19 |
| Mean attention entropy | 0.995 |
| Most focused position | 2 |
| Most focused base | T |
| Strongest base-type signal | G |

### 8.2 圖與解釋

![Base type attention profiles](07_validation/xai_reports/outputs/conditional_generation_xai/figures/base_type_attention_profiles.png)

這張圖比較生成 A/C/G/T 時，平均注意哪些 protein residues。如果四種 base 的 top residues 高度重疊，代表 generator 較像使用共享 site-level context，而不是每個 base 都有不同 residue rule。

![Per base top attention](07_validation/xai_reports/outputs/conditional_generation_xai/figures/per_base_top_attention.png)

這張圖列出每個 DNA 位置最強的 protein-residue conditioning。重複出現的 residues 可以作為下一步 residue ablation 的優先測試對象。

![Conditioning entropy by position](07_validation/xai_reports/outputs/conditional_generation_xai/figures/conditioning_entropy_by_position.png)

Entropy 越低表示 attention 越集中於少數 residues。目前平均 entropy 接近 1，代表 attention 整體偏廣，需要搭配 residue ablation、null embedding generation 或 DPO token attribution 才能支持 causal claim。

---

## 9. DNA Latent Space

### 9.1 問題

DNA encoder 會把 aptamer sequence 壓成 embedding。Latent-space analysis 問的是：

```text
DNA embedding 是否保留 target family、sequence composition 或 Kd-related organization？
```

### 9.2 `explainable/` DNA latent figures

| 指標 | 數值 |
|---|---:|
| Total DNA samples | 958 |
| Thrombin samples | 83 |
| Other-target samples | 875 |
| Samples with KD | 717 |
| Thrombin samples with KD | 30 |
| Embedding dimension | 80 |
| t-SNE perplexity | 30 |

![DNA t-SNE main](explainable/03_dna_latent_space/dna_tsne3d_main.png)

![DNA t-SNE multiview](explainable/03_dna_latent_space/dna_tsne3d_multiview.png)

![DNA t-SNE KD](explainable/03_dna_latent_space/dna_tsne3d_kd.png)

### 9.3 `07_validation/xai_reports/` advanced latent figures

![Latent space clusters](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/latent_space_clusters.png)

Advanced pipeline 中，DNA encoder latent coordinates 被分為 6 群，silhouette=0.295。這是 representation audit，不是 proof。t-SNE / cluster 圖只能支持「有可檢查結構」，不能單獨證明 binding mechanism。

---

## 10. Kd Validation 與 Embedding Diagnostics

### 10.1 Kd behavior

| 指標 | 數值 |
|---|---:|
| Valid Kd rows | 717 |
| Targets represented | 224 |
| Pearson vs `log10(Kd)` | 0.5507 |
| Spearman vs `log10(Kd)` | 0.5632 |
| Advanced calibration slope | 1.3025 |
| Advanced calibration intercept | 1.1414 |

![KD prediction vs actual](explainable/04_kd_validation/kd_pred_vs_actual.png)

![KD residuals](explainable/04_kd_validation/kd_residuals.png)

![KD per target box](explainable/04_kd_validation/kd_per_target_box.png)

![KD joint t-SNE](explainable/04_kd_validation/kd_joint_tsne.png)

![KD joint UMAP](explainable/04_kd_validation/kd_joint_umap.png)

![KD calibration reliability](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/kd_calibration_reliability.png)

### 10.2 Embedding diagnostics

`explainable/04_kd_validation/embedding_diagnostics/` 的 KNN locality 結果：

| Embedding | KNN Pearson | KNN Spearman | MAE log10(KD) | Target silhouette |
|---|---:|---:|---:|---:|
| site_emb | 0.483 | 0.465 | 0.742 | 0.196 |
| dna_emb | 0.860 | 0.805 | 0.257 | 0.269 |
| joint_emb | 0.537 | 0.506 | 0.714 | 0.220 |

`07_validation/xai_reports/outputs/advanced_xai_analysis/` 的 modality comparison 結果：

| Embedding | KNN Pearson | KNN Spearman | MAE log10(Kd) |
|---|---:|---:|---:|
| site_emb | 0.444 | 0.417 | 0.769 |
| dna_emb | 0.495 | 0.447 | 0.748 |
| joint_emb | 0.517 | 0.480 | 0.730 |

![Embedding modality PCA KD](explainable/04_kd_validation/embedding_diagnostics/embedding_modality_pca_kd.png)

![Embedding KNN KD consistency](explainable/04_kd_validation/embedding_diagnostics/embedding_knn_kd_consistency.png)

![Embedding signal summary](explainable/04_kd_validation/embedding_diagnostics/embedding_signal_summary.png)

![Embedding modality comparison](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/embedding_modality_comparison.png)

![Embedding uncertainty proxy](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/embedding_uncertainty_proxy.png)

解讀方式：Kd correlation 支持模型有 affinity-informative signal；embedding KNN 則支持中間 representation 也保留 affinity neighborhood。不過 Kd 值受 assay condition、target preparation、buffer、temperature 影響，不能宣稱模型能精準取代實驗 Kd。

---

## 11. Biological / Rule-Based Property Validation

### 11.1 問題

Rule-based validation 問：

```text
模型輸出是否與人類可理解的 protein-site biology 對上？
例如 charge、hydrophobicity、H-bond potential、SASA、pocketness、density、aromaticity。
```

這裡刻意不以 GC content 或 G4 當作核心解釋，因為本模型是 general DNA aptamer model，thrombin 只是測試 target。更穩健的解釋應回到 protein-site residue chemistry and geometry。

### 11.2 Rule features vs model output

| Rule feature | Spearman vs model output | Pearson vs model output |
|---|---:|---:|
| sasa_norm_mean | 0.172 | 0.142 |
| charge_mean | -0.109 | -0.102 |
| charge_contact_mean | -0.105 | -0.115 |
| sasa_norm_contact_mean | 0.102 | 0.113 |
| aromaticity_mean | 0.094 | 0.081 |

### 11.3 Rule features vs experimental `log10(KD)`

| Rule feature | Spearman vs `log10(KD)` | Pearson vs `log10(KD)` |
|---|---:|---:|
| sasa_norm_contact_mean | 0.118 | 0.122 |
| sasa_norm_mean | 0.117 | 0.106 |
| hydrophobicity_mean | -0.089 | -0.073 |
| charge_mean | -0.072 | -0.078 |
| charge_contact_mean | -0.068 | -0.087 |

### 11.4 圖與解釋

![Rule feature correlation heatmap](explainable/07_rule_based_site_feature_validation/figures/rule_feature_correlation_heatmap.png)

![Contact vs noncontact rule feature shift](explainable/07_rule_based_site_feature_validation/figures/contact_vs_noncontact_rule_feature_shift.png)

![Top rule features vs model output](explainable/07_rule_based_site_feature_validation/figures/top_rule_features_vs_model_output.png)

![SHAP rule feature alignment](explainable/07_rule_based_site_feature_validation/figures/shap_rule_feature_alignment.png)

![Biological property correlation](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/biological_property_correlation.png)

![Protein site property clusters](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/protein_site_property_clusters.png)

解讀方式：這些 correlation 不大，但方向與特徵類型合理。Binding 本來就是多因素，若單一 rule correlation 過高，反而可能是 shortcut。弱到中度、多因素對齊比較符合 aptamer-protein binding 的複雜性。

---

## 12. Sequence Property / Shortcut Risk

`07_validation/xai_reports/outputs/advanced_xai_analysis/` 另外檢查 simple DNA sequence properties 與 model output / Kd 的關係。

| Sequence feature | Output | Spearman |
|---|---|---:|
| sequence_length | kd_pred_raw | 0.433 |
| G fraction | kd_pred_raw | -0.250 |
| C fraction | kd_pred_raw | 0.228 |
| A fraction | kd_pred_raw | 0.222 |
| G4-like proxy | kd_pred_raw | -0.101 |

![Sequence property affinity correlation](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/sequence_property_affinity_correlation.png)

這張圖的用途是檢查 shortcut risk。G-rich / GC-rich patterns 對 thrombin aptamers 可能是真實 biology，但若模型對所有 targets 都偏好 G-rich 或某種 length pattern，就可能是 sequence prior 或 dataset bias。

建議後續 controls：

1. length-matched shuffled controls
2. GC-matched shuffled controls
3. motif-destroyed controls
4. target-swap controls
5. conditioned vs null embedding generation

---

## 13. Residue-Level XAI

### 13.1 問題

Residue-level XAI 固定一條 aptamer sequence 和一個 protein site，問：

```text
哪些 protein residues 與 x_lock features 影響 scorer compatibility score？
遮蔽 residue 或替換 residue identity 時，模型分數如何改變？
```

### 13.2 Smoke-test example

| Field | Value |
|---|---|
| Sample ID | `LIT__P11140_101_DNA_COMPLEX__S2` |
| Sequence | `CAGCTCAGAAGCTTGATCCTGTGAGCGAAAATCCGGAGTAGAGGAGCAGCTGGGTGCTGACTCGAAGTCGTGCATCTGCA` |
| Baseline compatibility | 5.9257 |
| Baseline Kd proxy | 0.3434 |
| Top residues | `B:48`, `B:46`, `R59`, `R58`, `B:47` |
| Top x_lock features | Surface Exposure, Planarity, Linearity, B-factor, Density |
| Largest occlusion drop | 0.0966 |
| Best counterfactual gain | 0.1771 |

### 13.3 圖與解釋

![Top residues integrated gradients](07_validation/xai_reports/outputs/residue_level_xai_smoke/figures/top_residues_integrated_gradients.png)

Integrated Gradients 找出對 scorer compatibility 有較高 attribution 的 residues。

![Top residues occlusion](07_validation/xai_reports/outputs/residue_level_xai_smoke/figures/top_residues_occlusion.png)

Occlusion 是更接近 intervention 的測試：遮蔽某 residue 後分數下降，表示模型在這個 pair 上依賴該 residue 資訊。

![x_lock feature attribution](07_validation/xai_reports/outputs/residue_level_xai_smoke/figures/xlock_feature_attribution.png)

Feature attribution 顯示該 pair 中哪些 x_lock features 較重要。

![Counterfactual residue swap heatmap](07_validation/xai_reports/outputs/residue_level_xai_smoke/figures/counterfactual_residue_swap_heatmap.png)

Counterfactual scan 掃描 amino-acid identity one-hot changes 對 score 的影響。它適合產生 mutation hypothesis，但沒有重建 side-chain geometry 或 protein relaxation，因此不能等同實驗突變自由能。

### 13.4 GNN smoke / all-site annotation variants

![GNN smoke IG residues](07_validation/xai_reports/outputs/residue_level_xai_gnn_smoke/figures/top_residues_integrated_gradients.png)

![GNN smoke occlusion](07_validation/xai_reports/outputs/residue_level_xai_gnn_smoke/figures/top_residues_occlusion.png)

![GNN smoke xlock attribution](07_validation/xai_reports/outputs/residue_level_xai_gnn_smoke/figures/xlock_feature_attribution.png)

![GNN smoke counterfactual](07_validation/xai_reports/outputs/residue_level_xai_gnn_smoke/figures/counterfactual_residue_swap_heatmap.png)

![All-site rank001 IG residues](07_validation/xai_reports/outputs/all_site_xai_annotator_smoke/rank_001_D_S1/figures/top_residues_integrated_gradients.png)

![All-site rank001 occlusion](07_validation/xai_reports/outputs/all_site_xai_annotator_smoke/rank_001_D_S1/figures/top_residues_occlusion.png)

![All-site rank001 xlock attribution](07_validation/xai_reports/outputs/all_site_xai_annotator_smoke/rank_001_D_S1/figures/xlock_feature_attribution.png)

![All-site rank001 counterfactual](07_validation/xai_reports/outputs/all_site_xai_annotator_smoke/rank_001_D_S1/figures/counterfactual_residue_swap_heatmap.png)

---

## 14. Advanced XAI Integrated Figures

`07_validation/xai_reports/outputs/advanced_xai_analysis/Advanced_XAI_Report.md` 把多個分析集中成一套 paper-ready diagnostic figures。

![Feature attribution grouped](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/feature_attribution_grouped.png)

![Attention contact enrichment](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/attention_contact_enrichment.png)

![Attention entropy by position](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/attention_entropy_by_position.png)

![E2E behavior controls](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/e2e_behavior_controls.png)

這些圖和 `explainable/` 中的任務圖互補：`explainable/` 更像逐任務口試材料，`07_validation/xai_reports/advanced_xai_analysis` 更像一鍵重跑後的整合報告。

---

## 15. End-to-End Behavior Validation

### 15.1 問題

E2E behavior validation 把模型當黑盒，問 controlled sequence / target perturbations 是否造成合理 score changes。

### 15.2 Golden-case results

| Case | Type | Thrombin score | Unrelated score | Interpretation |
|---|---|---:|---:|---|
| thrombin_tba_15 | known_positive | 4.254 | 2.412 | Correct target higher than unrelated site |
| thrombin_hd22_like | known_positive | -0.094 | 4.270 | Fails this chosen-site specificity check |
| thrombin_tba_shuffle | shuffled_control | 4.392 | 2.783 | Shuffled control remains high |
| thrombin_tba_g_mut | motif_mutation | 1.368 | 3.303 | Mutation lowers thrombin score, unrelated remains high |
| random_len15 | random_control | 0.455 | 4.961 | Unrelated-site false-positive risk |
| random_gc_matched | gc_matched_control | 3.821 | 2.143 | GC/G-rich control remains high for thrombin |
| target_swap_tba | target_swap | 4.254 | 2.412 | Same as TBA pair in this setup |

![Golden case score plot](explainable/05_e2e_behavior_validation/golden_case_score_plot.png)

解讀方式：這個結果很有價值，因為它不是只報喜。TBA-like positive 對 thrombin site 較高、motif mutation 降低 thrombin score，支持模型有部分合理行為；但 shuffled、GC-matched、random/unrelated 高分揭露 false-positive 和 sequence-prior risk。這些應該作為下一階段模型改進與 validation design 的依據。

---

## 16. All-Site XAI Annotation

`07_validation/xai_reports/all_site_xai_annotator.py` 的目的，是把 residue-level XAI annotation 加到 ranked candidate table。

主要輸出：

| Output | 內容 |
|---|---|
| `07_validation/xai_reports/outputs/all_site_xai_annotator_smoke/ranked_candidates_all_sites_xai.csv` | ranked candidates + XAI annotations |
| `07_validation/xai_reports/outputs/all_site_xai_annotator_smoke/all_site_xai_annotations.json` | structured annotation |
| `07_validation/xai_reports/outputs/all_site_xai_annotator_smoke/rank_001_D_S1/` | top-ranked site 的 residue-level report/figures/tables |

這個模組對實際 candidate prioritization 很重要，因為它讓每個候選 site / sequence 不只是一個分數，而有「哪些 residues / features 支持這個分數」的可追蹤說明。

---

## 17. 檔案與產物索引

### 17.1 `explainable/` 主索引

| Task | Folder | 主問題 | 主要輸出 |
|---|---|---|---|
| 01 | `explainable/01_scorer_shap/` | 哪些 protein-site graph features 影響 scorer？ | SHAP bar, beeswarm, waterfall, dependence |
| 02 | `explainable/02_generator_attention/` | generator attention 是否讀取 protein residues / contacts？ | cross-attention heatmaps, contact-aware metrics |
| 03 | `explainable/03_dna_latent_space/` | DNA encoder 是否有 structured latent representation？ | 3D t-SNE, KD-colored thrombin subset |
| 04 | `explainable/04_kd_validation/` | model output / embeddings 是否保留 Kd signal？ | KD scatter, residuals, UMAP/t-SNE, embedding KNN |
| 05 | `explainable/05_e2e_behavior_validation/` | controlled biological inputs 是否產生合理 outputs？ | golden-case score plot/table |
| 06 | `explainable/06_publication_xai_panel/` | 能否組成口試/論文總覽圖？ | 3 張 publication panels |
| 07 | `explainable/07_rule_based_site_feature_validation/` | model output 是否與 protein-site rules 對齊？ | correlation heatmap, rule plots, SHAP alignment |

### 17.2 `07_validation/xai_reports/` 腳本索引

| Script | Purpose | Main output |
|---|---|---|
| `07_validation/xai_reports/advanced_xai_analysis.py` | latent space、Kd、feature attribution、attention、uncertainty、property correlation 整合 | `07_validation/xai_reports/outputs/advanced_xai_analysis/` |
| `07_validation/xai_reports/gradient_attribution.py` | saliency、Integrated Gradients、expected gradients | `07_validation/xai_reports/outputs/gradient_attribution_smoke/` |
| `07_validation/xai_reports/residue_level_xai.py` | residue-level IG、occlusion、counterfactual scan | `07_validation/xai_reports/outputs/residue_level_xai_smoke/` |
| `07_validation/xai_reports/all_site_xai_annotator.py` | ranked candidate table 加上 residue-level XAI annotation | `07_validation/xai_reports/outputs/all_site_xai_annotator_smoke/` |
| `07_validation/xai_reports/conditional_generation_xai.py` | 依 DNA position 與 A/C/G/T 分析 generator cross-attention | `07_validation/xai_reports/outputs/conditional_generation_xai/` |

### 17.3 重要資料表

| File | 內容 |
|---|---|
| `explainable/01_scorer_shap/test_rows.csv` | SHAP 測試樣本 |
| `explainable/01_scorer_shap/test_xlocks.npy` | SHAP 對應 protein-site feature matrix |
| `explainable/01_scorer_shap/shap_values.npy` | SHAP values |
| `explainable/02_generator_attention/heatmaps.npy` | generator cross-attention heatmaps |
| `explainable/02_generator_attention/residue_labels.npy` | residue labels |
| `explainable/02_generator_attention/sequences.txt` | generated sequences |
| `explainable/03_dna_latent_space/dna_tsne3d_embeddings.csv` | DNA t-SNE coordinates 與 metadata |
| `explainable/04_kd_validation/kd_results.csv` | KD validation table |
| `explainable/04_kd_validation/embedding_diagnostics/embedding_diagnostics_metrics.csv` | embedding KNN metrics |
| `explainable/05_e2e_behavior_validation/golden_case_inference_results.csv` | golden-case scorer outputs |
| `explainable/07_rule_based_site_feature_validation/tables/site_rule_features.csv` | graph-level site rule features |
| `explainable/07_rule_based_site_feature_validation/tables/rule_feature_correlations.csv` | rule feature correlations |
| `explainable/07_rule_based_site_feature_validation/tables/shap_rule_feature_alignment.csv` | SHAP / rule alignment |
| `07_validation/xai_reports/outputs/advanced_xai_analysis/tables/*.csv` | advanced analysis 所有彙整表 |
| `07_validation/xai_reports/outputs/conditional_generation_xai/tables/*.csv` | per-position/base-type generation explanation |
| `07_validation/xai_reports/outputs/residue_level_xai_smoke/tables/*.csv` | residue attribution / occlusion / counterfactual tables |

---

## 18. 完整圖庫

以下盡量納入兩個資料夾中所有主要 PNG 圖。PDF 版本多數是同圖的向量版，README 以 PNG 顯示為主。

### 18.1 `explainable/01_scorer_shap`

![shap_bar_top15](explainable/01_scorer_shap/shap_bar_top15.png)

![shap_dependence_top2](explainable/01_scorer_shap/shap_dependence_top2.png)

![shap_summary_beeswarm](explainable/01_scorer_shap/shap_summary_beeswarm.png)

![shap_summary_beeswarm_publication](explainable/01_scorer_shap/shap_summary_beeswarm_publication.png)

![shap_waterfall_high_score](explainable/01_scorer_shap/shap_waterfall_high_score.png)

![shap_waterfall_low_score](explainable/01_scorer_shap/shap_waterfall_low_score.png)

### 18.2 `explainable/02_generator_attention`

![cross_attn_mean](explainable/02_generator_attention/cross_attn_mean.png)

![cross_attn_residue_importance](explainable/02_generator_attention/cross_attn_residue_importance.png)

![cross_attn_seq1](explainable/02_generator_attention/cross_attn_seq1.png)

![all_sites_contact_attention_summary](explainable/02_generator_attention/contact_aware/all_sites_contact_attention_summary.png)

![contact_aware_cross_attention_bar](explainable/02_generator_attention/contact_aware/contact_aware_cross_attention_bar.png)

![contact_aware_cross_attention_heatmap](explainable/02_generator_attention/contact_aware/contact_aware_cross_attention_heatmap.png)

![D_S1_contact_aware_cross_attention_bar](explainable/02_generator_attention/contact_aware/D_S1/contact_aware_cross_attention_bar.png)

![D_S1_contact_aware_cross_attention_heatmap](explainable/02_generator_attention/contact_aware/D_S1/contact_aware_cross_attention_heatmap.png)

![D_S2_contact_aware_cross_attention_bar](explainable/02_generator_attention/contact_aware/D_S2/contact_aware_cross_attention_bar.png)

![D_S2_contact_aware_cross_attention_heatmap](explainable/02_generator_attention/contact_aware/D_S2/contact_aware_cross_attention_heatmap.png)

### 18.3 `explainable/03_dna_latent_space`

![dna_tsne3d_kd](explainable/03_dna_latent_space/dna_tsne3d_kd.png)

![dna_tsne3d_main](explainable/03_dna_latent_space/dna_tsne3d_main.png)

![dna_tsne3d_multiview](explainable/03_dna_latent_space/dna_tsne3d_multiview.png)

### 18.4 `explainable/04_kd_validation`

![kd_joint_tsne](explainable/04_kd_validation/kd_joint_tsne.png)

![kd_joint_umap](explainable/04_kd_validation/kd_joint_umap.png)

![kd_per_target_box](explainable/04_kd_validation/kd_per_target_box.png)

![kd_pred_vs_actual](explainable/04_kd_validation/kd_pred_vs_actual.png)

![kd_residuals](explainable/04_kd_validation/kd_residuals.png)

![embedding_knn_kd_consistency](explainable/04_kd_validation/embedding_diagnostics/embedding_knn_kd_consistency.png)

![embedding_modality_pca_kd](explainable/04_kd_validation/embedding_diagnostics/embedding_modality_pca_kd.png)

![embedding_signal_summary](explainable/04_kd_validation/embedding_diagnostics/embedding_signal_summary.png)

### 18.5 `explainable/05_e2e_behavior_validation`

![golden_case_score_plot](explainable/05_e2e_behavior_validation/golden_case_score_plot.png)

### 18.6 `explainable/06_publication_xai_panel`

![figure_model_behavior_diagnostics_panel](explainable/06_publication_xai_panel/figure_model_behavior_diagnostics_panel.png)

![figure_ultimate_oral_defense_explainability_panel](explainable/06_publication_xai_panel/figure_ultimate_oral_defense_explainability_panel.png)

![figure_xai_trust_chain_panel](explainable/06_publication_xai_panel/figure_xai_trust_chain_panel.png)

### 18.7 `explainable/07_rule_based_site_feature_validation`

![contact_vs_noncontact_rule_feature_shift](explainable/07_rule_based_site_feature_validation/figures/contact_vs_noncontact_rule_feature_shift.png)

![rule_feature_correlation_heatmap](explainable/07_rule_based_site_feature_validation/figures/rule_feature_correlation_heatmap.png)

![shap_rule_feature_alignment](explainable/07_rule_based_site_feature_validation/figures/shap_rule_feature_alignment.png)

![top_rule_features_vs_model_output](explainable/07_rule_based_site_feature_validation/figures/top_rule_features_vs_model_output.png)

### 18.8 `07_validation/xai_reports/outputs/advanced_xai_analysis`

![attention_contact_enrichment](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/attention_contact_enrichment.png)

![attention_entropy_by_position](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/attention_entropy_by_position.png)

![biological_property_correlation](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/biological_property_correlation.png)

![e2e_behavior_controls](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/e2e_behavior_controls.png)

![embedding_modality_comparison](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/embedding_modality_comparison.png)

![embedding_uncertainty_proxy](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/embedding_uncertainty_proxy.png)

![feature_attribution_grouped](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/feature_attribution_grouped.png)

![kd_calibration_reliability](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/kd_calibration_reliability.png)

![latent_space_clusters](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/latent_space_clusters.png)

![protein_site_property_clusters](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/protein_site_property_clusters.png)

![sequence_property_affinity_correlation](07_validation/xai_reports/outputs/advanced_xai_analysis/figures/sequence_property_affinity_correlation.png)

### 18.9 `07_validation/xai_reports/outputs/conditional_generation_xai`

![base_type_attention_profiles](07_validation/xai_reports/outputs/conditional_generation_xai/figures/base_type_attention_profiles.png)

![conditioning_entropy_by_position](07_validation/xai_reports/outputs/conditional_generation_xai/figures/conditioning_entropy_by_position.png)

![per_base_top_attention](07_validation/xai_reports/outputs/conditional_generation_xai/figures/per_base_top_attention.png)

### 18.10 `07_validation/xai_reports/outputs/gradient_attribution_smoke`

![expected_gradients_top_features](07_validation/xai_reports/outputs/gradient_attribution_smoke/expected_gradients_top_features.png)

![integrated_gradients_top_features](07_validation/xai_reports/outputs/gradient_attribution_smoke/integrated_gradients_top_features.png)

![saliency_top_features](07_validation/xai_reports/outputs/gradient_attribution_smoke/saliency_top_features.png)

### 18.11 `07_validation/xai_reports/outputs/residue_level_xai_smoke`

![residue_counterfactual_residue_swap_heatmap](07_validation/xai_reports/outputs/residue_level_xai_smoke/figures/counterfactual_residue_swap_heatmap.png)

![residue_top_residues_integrated_gradients](07_validation/xai_reports/outputs/residue_level_xai_smoke/figures/top_residues_integrated_gradients.png)

![residue_top_residues_occlusion](07_validation/xai_reports/outputs/residue_level_xai_smoke/figures/top_residues_occlusion.png)

![residue_xlock_feature_attribution](07_validation/xai_reports/outputs/residue_level_xai_smoke/figures/xlock_feature_attribution.png)

### 18.12 `07_validation/xai_reports/outputs/residue_level_xai_gnn_smoke`

![gnn_counterfactual_residue_swap_heatmap](07_validation/xai_reports/outputs/residue_level_xai_gnn_smoke/figures/counterfactual_residue_swap_heatmap.png)

![gnn_top_residues_integrated_gradients](07_validation/xai_reports/outputs/residue_level_xai_gnn_smoke/figures/top_residues_integrated_gradients.png)

![gnn_top_residues_occlusion](07_validation/xai_reports/outputs/residue_level_xai_gnn_smoke/figures/top_residues_occlusion.png)

![gnn_xlock_feature_attribution](07_validation/xai_reports/outputs/residue_level_xai_gnn_smoke/figures/xlock_feature_attribution.png)

### 18.13 `07_validation/xai_reports/outputs/all_site_xai_annotator_smoke/rank_001_D_S1`

![rank001_counterfactual_residue_swap_heatmap](07_validation/xai_reports/outputs/all_site_xai_annotator_smoke/rank_001_D_S1/figures/counterfactual_residue_swap_heatmap.png)

![rank001_top_residues_integrated_gradients](07_validation/xai_reports/outputs/all_site_xai_annotator_smoke/rank_001_D_S1/figures/top_residues_integrated_gradients.png)

![rank001_top_residues_occlusion](07_validation/xai_reports/outputs/all_site_xai_annotator_smoke/rank_001_D_S1/figures/top_residues_occlusion.png)

![rank001_xlock_feature_attribution](07_validation/xai_reports/outputs/all_site_xai_annotator_smoke/rank_001_D_S1/figures/xlock_feature_attribution.png)

---

## 19. 口試 / 報告建議說法

可以這樣總結：

> 我們把 XAI 拆成 feature、representation、behavior 三層。Feature level 顯示 scorer 主要使用 surface exposure、charge、B-factor、arginine、density 等具生物意義的 protein-site features。Representation level 顯示 Kd output 與 experimental `log10(Kd)` 有中度相關，embedding neighborhood 也保留 affinity-related signal。Generator cross-attention 顯示模型有讀取 protein-site context，但 contact-aware analysis 沒有顯著 enrichment，因此我們不把 attention overclaim 成 contact map。Behavior level 的 golden controls 顯示模型有非隨機行為，同時也揭露 shuffled、GC-rich 與 unrelated-site false-positive risk。整體而言，模型已具備 candidate prioritization 與 hypothesis generation 的可解釋基礎，但仍需要 residue ablation、null embedding generation、target-aware controls 與 wet-lab validation 才能進一步支持 causal binding mechanism。

---

## 20. 建議後續工作

| Priority | Analysis | 為什麼重要 |
|---:|---|---|
| 1 | Generator residue ablation | 驗證某 residue 是否真的改變第 i 個 DNA token probability |
| 2 | Conditioned vs null embedding generation | 分離 protein conditioning 與 DNA language-model prior |
| 3 | Site embedding probing | 檢查 site embedding 是否保留 charge、SASA、curvature、pocketness |
| 4 | DPO before/after distribution | 檢查 DPO 是否強化 G/T-rich 或其他 motif bias |
| 5 | Token-level DPO log-ratio | 定位 DPO 對哪些 DNA positions 施加偏好 |
| 6 | Length/GC-matched hard negatives | 控制 sequence-prior shortcut |
| 7 | Target-family split validation | 降低 sequence-family / target-family leakage |
| 8 | Wet-lab or docking follow-up | 將 model hypothesis 轉為外部驗證 |

---

## 21. 不建議過度宣稱的句子

| 不建議說法 | 建議改成 |
|---|---|
| Attention 證明 contact residues 驅動生成 | Attention 顯示 information routing；contact-aware enrichment 目前不顯著 |
| 模型已能精準預測 Kd | 模型具有 affinity-informative ranking/correlation signal |
| Counterfactual swap 等於真實突變效果 | Counterfactual swap 是 model-side hypothesis generator |
| t-SNE 證明序列被完美分群 | t-SNE 顯示可檢查的 representation structure |
| 模型完全理解 binding mechanism | 模型呈現多層、可檢查、部分符合生物邏輯的 evidence |

