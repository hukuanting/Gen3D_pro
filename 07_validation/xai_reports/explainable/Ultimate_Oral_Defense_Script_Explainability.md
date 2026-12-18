# 模型可解釋性與可視化口試講稿：完整產出盤點版

本文件整理 `explainable/` 內 7 個子任務的所有主要產出：圖、表、原始中間資料、做圖原因、分析邏輯、結果與可解讀的觀察。這一版的目標不是只挑最漂亮的圖，而是先把目前所有 evidence chain 完整攤開，方便後續再裁切成正式投影片版本。

本研究的核心問題是：我們的模型不是只輸出一個黑盒分數，而是能否在 feature level、representation level、behavior level 都觀察到符合生物物理直覺的規律。這裡的 thrombin 只是測試 target，不應把整個模型解讀成 thrombin-only 或 G4-only 模型；更重要的是蛋白質結合位點的胺基酸殘基化學性質、結構可及性、局部幾何，以及模型輸入到輸出的可驗證行為。

---

## 0. Explainability Evidence Chain 總覽

### 總覽圖

![Ultimate Explainability Panel](06_publication_xai_panel/figure_ultimate_oral_defense_explainability_panel.png)

![XAI Trust Chain Panel](06_publication_xai_panel/figure_xai_trust_chain_panel.png)

![Model Behavior Diagnostics Panel](06_publication_xai_panel/figure_model_behavior_diagnostics_panel.png)

### 口試講法

我們把可解釋性拆成三層。

第一層是 feature level：看 scorer 是否真的使用與蛋白質-DNA aptamer binding 相關的 residue/site features，例如 surface exposure、charge、arginine、local density、SASA、pocketness，而不是完全不可解釋的 latent shortcut。

第二層是 representation level：看 generator cross-attention、DNA latent space、embedding KNN 是否呈現 target、KD 或 protein-site conditioning 的結構。這一層不能直接證明因果，但可以檢查模型內部表徵是否有規律。

第三層是 behavior level：把模型當黑盒做 end-to-end 行為測試，觀察 known positive、mutation、shuffle、random、target swap 是否讓輸出有可預期差異。這一層特別重要，因為可解釋圖若不能連到 input-output 行為，就容易只停留在漂亮視覺化。

總結來說，我們目前的 evidence chain 支持「模型具有可檢查、非隨機、部分符合生物邏輯的行為」，但不能過度宣稱已證明真實 binding mechanism。最準確的說法是：這些圖建立了 candidate prioritization 和 hypothesis generation 的可解釋基礎，下一步仍需要 perturbation、contact-supervised validation 或 wet-lab 驗證。

---

## 1. 子任務一：Scorer SHAP Feature Attribution

### 產出資料與圖

| 類型 | 檔案 | 用途 |
|---|---|---|
| 圖 | `01_scorer_shap/shap_bar_top15.png` | Scorer 最重要 protein-site features 的 mean absolute SHAP 排名 |
| 圖 | `01_scorer_shap/shap_summary_beeswarm.png` | 全部樣本的 SHAP 分布與 feature value 顏色 |
| 圖 | `01_scorer_shap/shap_summary_beeswarm_publication.png` | 較適合口試/出版的 SHAP beeswarm 版本 |
| 圖 | `01_scorer_shap/shap_dependence_top2.png` | Top features 的 dependence pattern |
| 圖 | `01_scorer_shap/shap_waterfall_high_score.png` | 高分樣本的單一預測 waterfall explanation |
| 圖 | `01_scorer_shap/shap_waterfall_low_score.png` | 低分樣本的單一預測 waterfall explanation |
| 資料 | `01_scorer_shap/shap_values.npy` | SHAP tensor，形狀為 `[100, 33, 1]` |
| 資料 | `01_scorer_shap/test_xlocks.npy` | SHAP 對應的 protein-site feature matrix |
| 資料 | `01_scorer_shap/test_rows.csv` | 測試樣本來源與 traceability |
| 資料 | `01_scorer_shap/shap_method.txt` | SHAP 方法紀錄 |
| 程式 | `01_scorer_shap/regenerate_shap_beeswarm.py` | 重新產生 beeswarm 圖 |
| 文件 | `01_scorer_shap/Task_Report.md` | 任務摘要 |
| 文件 | `01_scorer_shap/Implementation_Plan.md` | 實作計畫 |

### 所有圖

![SHAP bar top15](01_scorer_shap/shap_bar_top15.png)

![SHAP beeswarm](01_scorer_shap/shap_summary_beeswarm.png)

![SHAP beeswarm publication](01_scorer_shap/shap_summary_beeswarm_publication.png)

![SHAP dependence top2](01_scorer_shap/shap_dependence_top2.png)

![SHAP waterfall high score](01_scorer_shap/shap_waterfall_high_score.png)

![SHAP waterfall low score](01_scorer_shap/shap_waterfall_low_score.png)

### 做圖原因

Scorer 的任務是根據 protein site 和 DNA aptamer 判斷 compatibility 或 affinity-related score。SHAP 的目的，是把模型輸出拆回到可解釋的 protein-site features，回答「模型到底依賴哪些殘基或結合位點特徵」。

這張圖不是直接解釋 DNA 序列，而是解釋 protein-site `x_lock` features 對 scorer output 的影響。這很重要，因為 general aptamer model 若只呈現 DNA motif，容易被誤解成只學到特定 target 或特定序列家族；protein-site feature attribution 則能把解釋拉回結合位點的生物物理性質。

### 分析邏輯

我們用 `shap.GradientExplainer` 對 100 個 held-out protein-site samples 計算 33 維 `x_lock` features 的 attribution。Bar plot 顯示平均絕對影響力，beeswarm 則同時呈現每個樣本的 SHAP value、feature value 高低，以及方向性。

### 主要結果

| Rank | Feature | Mean absolute attribution |
|---:|---|---:|
| 1 | Surface Exposure | 0.9160 |
| 2 | Charge | 0.5304 |
| 3 | B-factor norm | 0.4616 |
| 4 | AA_ARG | 0.2104 |
| 5 | Density | 0.1474 |
| 6 | AA_ALA | 0.1103 |
| 7 | AA_HIS | 0.0975 |
| 8 | Aromaticity | 0.0961 |
| 9 | AA_LEU | 0.0801 |
| 10 | AA_PHE | 0.0740 |

### 可以怎麼解讀

Surface exposure 排第一是合理的，因為 aptamer 只能接觸 solvent-accessible residues，埋在蛋白質核心的殘基不應主導 binding prediction。Charge 和 arginine 重要也符合 DNA phosphate backbone 與正電殘基之間的 electrostatic attraction。B-factor 代表局部柔性或結構不確定性，可能與 binding site 可塑性相關。

Beeswarm 圖補足 bar plot 的不足：bar plot 只說誰重要，beeswarm 會說在不同樣本中 feature value 高低如何推動模型輸出。口試時可以說：這證明 scorer 的重要訊號不是完全不可解釋，而是集中在與 nucleic-acid binding surface 相關的 features。不過 SHAP 是 model behavior explanation，不是因果證明，仍需 residue masking 或 in silico mutagenesis 來驗證。

---

## 2. 子任務二：Generator Cross-Attention 與 Contact-Aware Attention

### 產出資料與圖

| 類型 | 檔案 | 用途 |
|---|---|---|
| 圖 | `02_generator_attention/cross_attn_seq1.png` | 單一生成序列的 cross-attention heatmap |
| 圖 | `02_generator_attention/cross_attn_mean.png` | 多序列平均 cross-attention heatmap |
| 圖 | `02_generator_attention/cross_attn_residue_importance.png` | residue-level mean attention ranking |
| 圖 | `02_generator_attention/contact_aware/all_sites_contact_attention_summary.png` | S1/S2 contact vs non-contact attention summary |
| 圖 | `02_generator_attention/contact_aware/contact_aware_cross_attention_bar.png` | 初版 contact-aware residue bar |
| 圖 | `02_generator_attention/contact_aware/contact_aware_cross_attention_heatmap.png` | 初版 contact-aware heatmap |
| 圖 | `02_generator_attention/contact_aware/D_S1/contact_aware_cross_attention_bar.png` | HD22 D_S1 contact-aware bar |
| 圖 | `02_generator_attention/contact_aware/D_S1/contact_aware_cross_attention_heatmap.png` | HD22 D_S1 contact-aware heatmap |
| 圖 | `02_generator_attention/contact_aware/D_S2/contact_aware_cross_attention_bar.png` | HD22 D_S2 contact-aware bar |
| 圖 | `02_generator_attention/contact_aware/D_S2/contact_aware_cross_attention_heatmap.png` | HD22 D_S2 contact-aware heatmap |
| 資料 | `02_generator_attention/heatmaps.npy` | 原始 cross-attention heatmaps |
| 資料 | `02_generator_attention/residue_labels.npy` | residue label array |
| 資料 | `02_generator_attention/sequences.txt` | 生成序列 |
| 資料 | `02_generator_attention/contact_aware/all_sites_contact_attention_summary.csv` | S1/S2 attention enrichment summary |
| 資料 | `02_generator_attention/contact_aware/all_sites_contact_attention_metrics.json` | S1/S2 metrics |
| 資料 | `02_generator_attention/contact_aware/contact_aware_attention_weights.csv` | 初版 per-residue attention/contact weights |
| 資料 | `02_generator_attention/contact_aware/contact_aware_attention_metrics.json` | 初版 metrics |
| 資料 | `02_generator_attention/contact_aware/teacher_forced_attention_heatmap.npy` | teacher-forced attention matrix |
| 資料 | `02_generator_attention/contact_aware/D_S1/contact_aware_attention_weights.csv` | D_S1 per-residue weights |
| 資料 | `02_generator_attention/contact_aware/D_S1/contact_aware_attention_metrics.json` | D_S1 metrics |
| 資料 | `02_generator_attention/contact_aware/D_S1/teacher_forced_attention_heatmap.npy` | D_S1 teacher-forced heatmap |
| 資料 | `02_generator_attention/contact_aware/D_S2/contact_aware_attention_weights.csv` | D_S2 per-residue weights |
| 資料 | `02_generator_attention/contact_aware/D_S2/contact_aware_attention_metrics.json` | D_S2 metrics |
| 資料 | `02_generator_attention/contact_aware/D_S2/teacher_forced_attention_heatmap.npy` | D_S2 teacher-forced heatmap |
| 程式 | `02_generator_attention/contact_aware_attention.py` | contact-aware attention analysis |
| 文件 | `02_generator_attention/Task_Report.md` | 任務摘要 |
| 文件 | `02_generator_attention/contact_aware/Contact_Aware_Attention_Report.md` | contact-aware 分析報告 |
| 文件 | `02_generator_attention/Implementation_Plan.md` | 實作計畫 |

### 所有圖

![Cross attention seq1](02_generator_attention/cross_attn_seq1.png)

![Cross attention mean](02_generator_attention/cross_attn_mean.png)

![Cross attention residue importance](02_generator_attention/cross_attn_residue_importance.png)

![All-sites contact attention summary](02_generator_attention/contact_aware/all_sites_contact_attention_summary.png)

![Contact-aware bar](02_generator_attention/contact_aware/contact_aware_cross_attention_bar.png)

![Contact-aware heatmap](02_generator_attention/contact_aware/contact_aware_cross_attention_heatmap.png)

![D_S1 contact-aware bar](02_generator_attention/contact_aware/D_S1/contact_aware_cross_attention_bar.png)

![D_S1 contact-aware heatmap](02_generator_attention/contact_aware/D_S1/contact_aware_cross_attention_heatmap.png)

![D_S2 contact-aware bar](02_generator_attention/contact_aware/D_S2/contact_aware_cross_attention_bar.png)

![D_S2 contact-aware heatmap](02_generator_attention/contact_aware/D_S2/contact_aware_cross_attention_heatmap.png)

### 做圖原因

Generator cross-attention 用來回答：模型生成 DNA base 時，是否有看 protein site，而不是只像 DNA language model 一樣產生看似 aptamer-like 的序列。

Contact-aware attention 是更進一步的驗證：如果已知 protein-DNA contact residues 在 attention 圖上也有較高權重，那麼 generator attention 就更接近結構生物學上的 binding-interface explanation。使用者提供的 `hd22_ans.cif`、`thrombin.cif`、`model_S2_1.cif`、`model_S2_1.txt` 讓我們能把 attention 和已知 HD22/thrombin contact residue 做對照。

### 分析邏輯

一般 cross-attention：將生成 DNA 序列中每個 token 對 protein residues 的 attention weight 視覺化，並計算 residue 平均 attention。

Contact-aware analysis：因為 `model_S2_1.cif` 是針對 full HD22 binding context，而不是只針對 S2，所以分析同時納入 D_S1 和 D_S2。對每個 site，我們標記 contact residues，計算 contact nodes 與 non-contact nodes 的 mean attention、enrichment，以及 permutation p-value。

### 主要結果

一般 cross-attention top residues：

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

Contact-aware HD22 result：

| Site | Site nodes | Contact nodes | Contact mean | Non-contact mean | Enrichment | Permutation p-value |
|---|---:|---:|---:|---:|---:|---:|
| D_S1 | 85 | 28 | 0.0109 | 0.0122 | 0.90x | 0.8663 |
| D_S2 | 13 | 2 | 0.0745 | 0.0774 | 0.96x | 0.5950 |

### 可以怎麼解讀

一般 attention 圖支持 generator 具有 protein-conditioned generation signal。也就是說，生成 DNA 時，模型不是完全忽略 protein site。

但是 contact-aware analysis 的結果更保守：D_S1 與 D_S2 都沒有看到 contact residues 的 attention enrichment，contact mean 甚至略低於 non-contact mean。這不代表模型一定錯，而是代表目前這個 attention extraction 不能被強宣稱為 contact-residue importance。

口試時最精準的講法是：我們提出了一個合理的結構可解釋性檢驗，測試 generator attention 是否落在已知 HD22/thrombin contact residues；結果顯示 attention 比較像 broad protein-site conditioning，而不是直接 contact detector。這個 mixed result 反而是重要的科學結果，因為它界定了 attention 圖可解釋的邊界。

---

## 3. 子任務三：DNA Latent Space Visualization

### 產出資料與圖

| 類型 | 檔案 | 用途 |
|---|---|---|
| 圖 | `03_dna_latent_space/dna_tsne3d_main.png` | DNA latent space 主視角 |
| 圖 | `03_dna_latent_space/dna_tsne3d_multiview.png` | 4 個視角檢查是否 cherry-pick |
| 圖 | `03_dna_latent_space/dna_tsne3d_kd.png` | thrombin KD-focused t-SNE；thrombin 星號依 KD 上色，其他 target 灰點 |
| 資料 | `03_dna_latent_space/dna_tsne3d_embeddings.csv` | t-SNE coordinates 與 metadata |
| 資料 | `03_dna_latent_space/summary.json` | 樣本數與 t-SNE 設定 |
| 程式 | `03_dna_latent_space/visualize_dna_latent_space.py` | 重新產生 DNA latent plots |
| 文件 | `03_dna_latent_space/Task_Report.md` | 任務摘要 |
| 文件 | `03_dna_latent_space/Implementation_Plan.md` | 實作計畫 |

### 所有圖

![DNA t-SNE main](03_dna_latent_space/dna_tsne3d_main.png)

![DNA t-SNE multiview](03_dna_latent_space/dna_tsne3d_multiview.png)

![DNA t-SNE KD](03_dna_latent_space/dna_tsne3d_kd.png)

### 做圖原因

DNA encoder 會把 aptamer sequence 壓成 80 維 embedding。Latent space visualization 的目的，是檢查這些 embedding 是否呈現 target 或 KD 相關結構，而不是完全隨機散布。

`dna_tsne3d_kd.png` 特別針對 thrombin subset 設計：圖上的標籤只分成 thrombin 星號與 other target 灰色圓點；只有 thrombin 星號依 KD 上色。這樣可以避免讀者誤以為所有 target 都有 KD gradient，也避免將 thrombin 視為整個模型唯一任務。

### 分析邏輯

我們對 958 個 DNA samples 的 80 維 embedding 做 3D t-SNE，perplexity 為 30。其中 thrombin samples 為 83 個，有 KD 的 thrombin samples 為 30 個。主圖看整體 latent organization，多視角圖避免單一角度造成誤導，KD 圖則用 thrombin subset 檢查 affinity heterogeneity。

### 主要結果

| 指標 | 數值 |
|---|---:|
| Total DNA samples | 958 |
| Thrombin samples | 83 |
| Other-target samples | 875 |
| Samples with KD | 717 |
| Thrombin samples with KD | 30 |
| Embedding dimension | 80 |
| t-SNE perplexity | 30 |

### 可以怎麼解讀

這張圖支持 DNA encoder 學到可檢查的 representation。Thrombin points 可以放到整個 aptamer population 中比較，而 KD color 讓我們觀察 thrombin subset 內是否存在 affinity-related gradient。

但 t-SNE 是 qualitative visualization，不應宣稱全域距離代表真實生物距離。口試時應說：這張圖是 representation audit，不是 proof。若要做 quantitative claim，需要搭配 KD validation、embedding KNN、target-level split 或 clustering metrics。

---

## 4. 子任務四：KD Validation 與 Embedding Diagnostics

### 產出資料與圖

| 類型 | 檔案 | 用途 |
|---|---|---|
| 圖 | `04_kd_validation/kd_pred_vs_actual.png` | 模型 raw prediction 與 experimental log10(KD) 相關性 |
| 圖 | `04_kd_validation/kd_residuals.png` | residual 與系統性錯誤檢查 |
| 圖 | `04_kd_validation/kd_joint_tsne.png` | joint embedding t-SNE KD visualization |
| 圖 | `04_kd_validation/kd_joint_umap.png` | joint embedding UMAP KD visualization |
| 圖 | `04_kd_validation/kd_per_target_box.png` | 每個 target 的 KD 分布 |
| 圖 | `04_kd_validation/embedding_diagnostics/embedding_modality_pca_kd.png` | site/dna/joint embeddings 的 PCA KD view |
| 圖 | `04_kd_validation/embedding_diagnostics/embedding_knn_kd_consistency.png` | KNN KD locality consistency |
| 圖 | `04_kd_validation/embedding_diagnostics/embedding_signal_summary.png` | embedding signal summary |
| 資料 | `04_kd_validation/kd_results.csv` | 717 筆 KD validation 結果與 embeddings |
| 資料 | `04_kd_validation/embedding_diagnostics/embedding_diagnostics_metrics.csv` | embedding KNN metrics |
| 資料 | `04_kd_validation/embedding_diagnostics/embedding_diagnostics_metrics.json` | embedding diagnostics metrics |
| 程式 | `04_kd_validation/visualize_kd.py` | KD plots |
| 程式 | `04_kd_validation/embedding_diagnostics.py` | embedding diagnostics |
| 文件 | `04_kd_validation/Task_Report.md` | 任務摘要 |
| 文件 | `04_kd_validation/embedding_diagnostics/embedding_diagnostics_report.md` | embedding diagnostics 報告 |
| 文件 | `04_kd_validation/Implementation_Plan.md` | 實作計畫 |

### 所有圖

![KD prediction vs actual](04_kd_validation/kd_pred_vs_actual.png)

![KD residuals](04_kd_validation/kd_residuals.png)

![KD joint t-SNE](04_kd_validation/kd_joint_tsne.png)

![KD joint UMAP](04_kd_validation/kd_joint_umap.png)

![KD per-target box](04_kd_validation/kd_per_target_box.png)

![Embedding modality PCA KD](04_kd_validation/embedding_diagnostics/embedding_modality_pca_kd.png)

![Embedding KNN KD consistency](04_kd_validation/embedding_diagnostics/embedding_knn_kd_consistency.png)

![Embedding signal summary](04_kd_validation/embedding_diagnostics/embedding_signal_summary.png)

### 做圖原因

KD 是 binding affinity 的核心量化 label。若模型真的捕捉到 binding signal，模型輸出應與 experimental KD 有正向或單調相關，而不是完全隨機。

Embedding diagnostics 的目的則是進一步問：除了最終輸出，模型中間 representation 是否也保留 KD-related structure？如果 embedding space 中鄰近樣本有相似 KD，代表 latent representation 不是任意排列，而是帶有 affinity information。

### 分析邏輯

KD validation 使用 717 筆有效 KD rows，涵蓋 224 個 targets，計算 `kd_pred_raw` 與 `log10(KD)` 的 Pearson 與 Spearman correlation。Residual plot 檢查校準誤差與 target-specific bias。

Embedding diagnostics 對 `site_emb`、`dna_emb`、`joint_emb` 做 KNN locality test：每個樣本用 embedding space 中的近鄰 KD 估計自己的 KD，觀察 KNN Pearson、KNN Spearman、MAE，以及 target silhouette。

### 主要結果

KD validation：

| 指標 | 數值 |
|---|---:|
| Valid KD rows | 717 |
| Targets represented | 224 |
| Pearson log10(KD) vs raw model output | 0.5507 |
| Spearman log10(KD) vs raw model output | 0.5632 |

Embedding diagnostics：

| Embedding | KNN Pearson | KNN Spearman | MAE log10(KD) | Target silhouette |
|---|---:|---:|---:|---:|
| site_emb | 0.483 | 0.465 | 0.742 | 0.196 |
| dna_emb | 0.860 | 0.805 | 0.257 | 0.269 |
| joint_emb | 0.537 | 0.506 | 0.714 | 0.220 |

### 可以怎麼解讀

KD scatter plot 顯示模型輸出與 experimental affinity 有中度相關，Spearman 0.5632 代表 rank order 也被部分保留。這支持模型不是隨機輸出，而是抓到跨 target 的 affinity-related signal。

Residual plot 用來提醒限制：KD label 來自不同 assay、不同條件，絕對值校準不可能完美；一些 target 可能有系統性偏差。

Embedding KNN 中 `dna_emb` 的 KD locality 最強，Spearman 0.805。這代表 DNA representation 對 KD 很有資訊量，但也要謹慎，因為 sequence family、target family 與 KD label distribution 可能糾纏。口試時建議說：這是強 representation-level evidence，但不能單獨證明 target-specific causal binding。

---

## 5. 子任務五：End-to-End Behavior Validation

### 產出資料與圖

| 類型 | 檔案 | 用途 |
|---|---|---|
| 圖 | `05_e2e_behavior_validation/golden_case_score_plot.png` | golden-case controls 的 scorer output 比較 |
| 資料 | `05_e2e_behavior_validation/golden_case_inference_results.csv` | 14 筆 scorer inference 結果 |
| 資料 | `05_e2e_behavior_validation/golden_case_inference_summary.json` | inference summary |
| 資料 | `05_e2e_behavior_validation/golden_cases.csv` | golden-case input definitions |
| 資料 | `05_e2e_behavior_validation/pass_fail_summary.json` | pass/fail 摘要 |
| 程式 | `05_e2e_behavior_validation/run_golden_case_inference.py` | 執行 golden-case inference |
| 文件 | `05_e2e_behavior_validation/Task_Report.md` | 任務摘要 |
| 文件 | `05_e2e_behavior_validation/Implementation_Plan.md` | 實作計畫 |

### 所有圖

![Golden case score plot](05_e2e_behavior_validation/golden_case_score_plot.png)

### 做圖原因

E2E validation 把模型暫時當黑盒，檢查不同 biological input 是否造成有規律的 output 差異。這比只看 SHAP 或 latent space 更接近「模型是否可測試」。

這裡的重點不是證明 wet-lab binding，而是建立 behavior contract。例如 known binder 應高於 random control；motif mutation 應降低分數；target swap 不應仍然同樣高；GC-matched control 不應完全複製 positive behavior。

### 分析邏輯

我們選一個 thrombin site graph 與一個 unrelated site graph，對同一組 sequence controls 做 scorer inference。Controls 包含 TBA-like positive、HD22-like positive、shuffled TBA、motif mutation、random sequence、GC-matched sequence、target swap。

### 主要結果

| Case | Thrombin score | Unrelated score | 觀察 |
|---|---:|---:|---|
| TBA-like | 4.254 | 2.412 | thrombin site 較高，符合預期 |
| HD22-like | -0.094 | 4.270 | chosen-site specificity check 失敗 |
| Shuffled TBA | 4.392 | 2.783 | shuffled 仍高，sequence-order specificity 偏弱 |
| Motif mutation | 1.368 | 3.303 | thrombin score 降低，但 unrelated 偏高 |
| Random len15 | 0.455 | 4.961 | unrelated false-positive risk 明顯 |
| GC-matched | 3.821 | 2.143 | G/GC-rich control 仍高，需警惕 sequence prior |
| Target swap TBA | 4.254 | 2.412 | 與 TBA pair 相同，target swap 需更多 curated targets |

### 可以怎麼解讀

這張圖最重要的價值是「混合結果」。TBA-like 在 thrombin site 高於 unrelated site，表示模型有部分 target-aware signal；motif mutation 讓 thrombin score 下降，也支持模型對序列改變有反應。

但 shuffled TBA、GC-matched control、random against unrelated site 的高分，揭示模型可能有 broad aptamer-like sequence prior、site prior 或 false-positive risk。這些不是要隱藏的缺點，而是可解釋性研究中很重要的 failure-mode evidence。

口試時可以說：E2E 測試證明模型不是完全隨機，但也揭露目前模型尚未達到嚴格 target-specific discrimination。這讓後續改善方向很清楚：需要更強的 target-swap negatives、sequence-order controls、residue masking 與 split-aware validation。

---

## 6. 子任務六：Publication XAI Panel

### 產出資料與圖

| 類型 | 檔案 | 用途 |
|---|---|---|
| 圖 | `06_publication_xai_panel/figure_xai_trust_chain_panel.png` | SHAP、attention、KD、latent space 的 publication narrative panel |
| 圖 | `06_publication_xai_panel/figure_model_behavior_diagnostics_panel.png` | model behavior diagnostics panel |
| 圖 | `06_publication_xai_panel/figure_ultimate_oral_defense_explainability_panel.png` | 3x3 口試總覽 panel |
| 程式 | `06_publication_xai_panel/build_publication_panel.py` | 重新組合 publication panels |
| 文件 | `06_publication_xai_panel/Task_Report.md` | 任務摘要 |
| 文件 | `06_publication_xai_panel/Implementation_Plan.md` | 實作計畫 |

### 所有圖

![XAI trust chain panel](06_publication_xai_panel/figure_xai_trust_chain_panel.png)

![Model behavior diagnostics panel](06_publication_xai_panel/figure_model_behavior_diagnostics_panel.png)

![Ultimate oral defense explainability panel](06_publication_xai_panel/figure_ultimate_oral_defense_explainability_panel.png)

### 做圖原因

單張可解釋圖只能回答局部問題。Publication panel 的目的是把多種 evidence 放在同一張圖中，讓口試委員一眼看到：我們不是只靠一種 XAI 方法，而是用多層 evidence chain 交叉驗證模型。

### 分析邏輯

`figure_xai_trust_chain_panel.png` 用於正式敘事：feature attribution、generator attention、KD validation、DNA latent space。

`figure_model_behavior_diagnostics_panel.png` 用於討論模型限制：embedding KNN、golden-case inference、mixed behavior。

`figure_ultimate_oral_defense_explainability_panel.png` 是 3x3 總覽圖，涵蓋 scorer SHAP、generator attention、contact-aware attention、KD validation、DNA latent space、embedding KNN、rule-based validation、SHAP/rule alignment、E2E controls。

### 可以怎麼解讀

這三張 panel 的重點不是宣稱每個圖都完美，而是呈現一條完整且誠實的 trust chain。正向 evidence 包含 SHAP features 合理、KD correlation 中度、DNA embedding 保留 KD locality、rule-based features 與模型輸出有弱到中度關聯。限制 evidence 包含 contact-aware attention 沒有 enrichment、E2E controls 揭露 false-positive risk。

口試時建議先用 ultimate panel 當 overview，再逐一展開每個子任務。這樣老師會先理解整體邏輯，不會把單張圖誤解成全部結論。

---

## 7. 子任務七：Rule-Based Protein-Site Feature Validation

### 產出資料與圖

| 類型 | 檔案 | 用途 |
|---|---|---|
| 圖 | `07_rule_based_site_feature_validation/figures/rule_feature_correlation_heatmap.png` | protein-site rules 與 model output / KD 的 correlation heatmap |
| 圖 | `07_rule_based_site_feature_validation/figures/contact_vs_noncontact_rule_feature_shift.png` | contact vs non-contact rule feature shift |
| 圖 | `07_rule_based_site_feature_validation/figures/top_rule_features_vs_model_output.png` | top rule features 與 model output 的關係 |
| 圖 | `07_rule_based_site_feature_validation/figures/shap_rule_feature_alignment.png` | SHAP attribution 與 rule-feature correlation 對齊 |
| 資料 | `07_rule_based_site_feature_validation/tables/site_rule_features.csv` | 每筆樣本的 rule-based site features |
| 資料 | `07_rule_based_site_feature_validation/tables/rule_feature_correlations.csv` | rule features vs model/KD correlations |
| 資料 | `07_rule_based_site_feature_validation/tables/shap_rule_feature_alignment.csv` | SHAP 與 rule correlation 對照表 |
| 資料 | `07_rule_based_site_feature_validation/summary.json` | 分析摘要 |
| 程式 | `07_rule_based_site_feature_validation/rule_based_site_feature_validation.py` | rule-based validation pipeline |
| 文件 | `07_rule_based_site_feature_validation/Task_Report.md` | 任務摘要 |
| 文件 | `07_rule_based_site_feature_validation/Implementation_Plan.md` | 實作計畫 |

### 所有圖

![Rule feature correlation heatmap](07_rule_based_site_feature_validation/figures/rule_feature_correlation_heatmap.png)

![Contact vs non-contact rule feature shift](07_rule_based_site_feature_validation/figures/contact_vs_noncontact_rule_feature_shift.png)

![Top rule features vs model output](07_rule_based_site_feature_validation/figures/top_rule_features_vs_model_output.png)

![SHAP rule feature alignment](07_rule_based_site_feature_validation/figures/shap_rule_feature_alignment.png)

### 做圖原因

這個子任務回應一個關鍵問題：模型算出的東西，是否能與 rule-based protein-site biology 對上？

這裡的 rule-based 不是 GC content 或 G4，因為我們的模型是 general DNA aptamer model，thrombin 只是測試 target。更合理的 rule-based biology 應該來自蛋白質結合位點：胺基酸殘基帶電性、親疏水性、氫鍵 donor/acceptor、aromaticity、SASA/surface exposure、pocketness、local density、B-factor 等。

### 分析邏輯

我們從 717 筆 KD validation samples 與對應 site graph 的 `x_lock` features 建立 graph-level rule features，計算它們與 `model_kd_raw`、experimental `log10(KD)` 的 Pearson/Spearman correlation。再把 SHAP top features 與 rule correlations 做 alignment，檢查「模型認為重要的 features」是否也在 graph-level biological rules 中有訊號。

### 主要結果

Rule features vs model output：

| Rule feature | Spearman vs model output | Pearson vs model output |
|---|---:|---:|
| sasa_norm_mean | 0.172 | 0.142 |
| charge_mean | -0.109 | -0.102 |
| charge_contact_mean | -0.105 | -0.115 |
| sasa_norm_contact_mean | 0.102 | 0.113 |
| aromaticity_mean | 0.094 | 0.081 |

Rule features vs experimental log10(KD)：

| Rule feature | Spearman vs log10(KD) | Pearson vs log10(KD) |
|---|---:|---:|
| sasa_norm_contact_mean | 0.118 | 0.122 |
| sasa_norm_mean | 0.117 | 0.106 |
| hydrophobicity_mean | -0.089 | -0.073 |
| charge_mean | -0.072 | -0.078 |
| charge_contact_mean | -0.068 | -0.087 |

SHAP vs rule alignment：

| Rule feature | Mean absolute SHAP | Absolute Spearman vs model output |
|---|---:|---:|
| surface_exposure | 0.9160 | 0.058 |
| charge | 0.5304 | 0.109 |
| b_factor_norm | 0.4616 | 0.000 |
| density | 0.1474 | 0.032 |
| aromaticity | 0.0961 | 0.094 |
| pocketness | 0.0574 | 0.066 |
| hydrophobicity | 0.0516 | 0.066 |

### 可以怎麼解讀

這些 correlation 不大，但方向上有生物意義。SASA/surface exposure 與模型輸出、experimental KD 都有正相關；charge/contact charge 也有訊號，符合 DNA aptamer binding 常受到 electrostatics 與 surface accessibility 影響的直覺。

更重要的是：我們不期待單一 rule 解釋所有 binding。Aptamer binding 是多因素事件，包含 electrostatics、shape complementarity、hydrogen bonding、stacking、local flexibility、solvent exposure。若某一個 rule correlation 過高，反而可能是 shortcut。現在看到的是弱到中度、多因素的對齊，較符合 general aptamer binding 的複雜性。

口試時可以說：rule-based validation 把模型解釋從「模型自己說重要」推進到「模型訊號是否能與已知 protein-site chemistry 對照」。這是目前最接近生物邏輯驗證的一組圖。

---

## 8. 補充原始資料與結構檔

| 類型 | 檔案 | 用途 |
|---|---|---|
| 結構 | `hd22_ans.cif` | HD22/thrombin known binding-site complex，用於 contact labels |
| 結構 | `thrombin.cif` | pure thrombin structure |
| 結構 | `model_S2_1.cif` | AlphaFold-predicted full-HD22 design complex |
| 序列 | `model_S2_1.txt` | 預測 aptamer sequence：`TGGGGGCGTAGTGGGTGGGTAGGTGGTGGGGA` |
| 表格 | `Thrombin.xlsx` | thrombin-related source table |
| 文件 | `Explainability_Task_Index.md` | explainability 任務索引 |
| 文件 | `Curation_Report.md` | explainable folder 整理紀錄 |

這些檔案是 contact-aware attention 與 thrombin-focused interpretation 的依據。特別要注意：`model_S2_1.cif` 應被視為 full-HD22 design context，因此 S1、S2 都要分析，不能只報 S2。

---

## 9. 口試總結講稿

我們的研究目標是建立一個 general DNA aptamer model，並檢查它是否具有可解釋、可驗證的行為。因為 aptamer binding 涉及 DNA sequence、protein binding site、結構可及性、電荷、局部幾何與實驗 KD noise，所以單一圖不能證明模型正確。我們採用多層 evidence chain 來檢查模型。

第一，在 scorer SHAP 中，模型最依賴 surface exposure、charge、B-factor、arginine、density 等 protein-site features。這些 features 都與 nucleic-acid binding surface 有合理關係，因此支持 scorer 不是完全黑盒，也不是只依賴無法解釋的 embedding。

第二，在 generator cross-attention 中，我們看到生成 DNA 時存在 protein-site conditioning signal。進一步把 HD22/thrombin known contact residues 標到 attention 上，發現 S1 與 S2 都沒有 contact enrichment。這個結果限制了我們對 attention 的解讀：它目前更像 broad protein-site conditioning，而不是直接 contact-residue detector。

第三，在 KD validation 中，717 筆、224 個 target 的結果顯示模型輸出與 experimental log10(KD) 有中度相關，Pearson 0.5507、Spearman 0.5632。這支持模型有 affinity-related signal，但 residual plot 也提醒 KD assay heterogeneity 與 target-specific calibration error。

第四，在 DNA latent space 和 embedding diagnostics 中，我們看到 DNA embedding 有可檢查的結構，且 KNN KD locality 在 `dna_emb` 中最強，Spearman 達 0.805。這表示 representation 保留 KD 訊號，但也必須小心 sequence-family leakage 或 target-family bias。

第五，在 E2E golden-case validation 中，TBA-like positive 對 thrombin site 分數高於 unrelated site，motif mutation 也降低 thrombin score；但 shuffled、GC-matched、random/unrelated controls 暴露 false-positive 和 sequence-prior risk。這代表模型不是隨機，但仍未達到嚴格 target-specific 行為。

第六，在 rule-based protein-site validation 中，我們把模型輸出與 residue charge、hydrophobicity、H-bond potential、SASA、surface exposure、pocketness、density 等生物物理 rules 對照，觀察到弱到中度、多因素的 correlation。這種結果比單一超強 correlation 更合理，因為 aptamer binding 本來就不是單一 feature 決定。

因此，我們目前最合理的結論是：本模型具有可觀察、可測試、部分符合蛋白質-DNA aptamer binding 生物邏輯的可解釋性 evidence。這些結果足以支持模型作為 candidate prioritization 與 hypothesis generation 工具，但還不能宣稱完全證明 binding mechanism。下一步應做更嚴格的 target-level split、residue masking、in silico mutagenesis、contact-supervised attention loss，以及最終 wet-lab validation。

---

## 10. 口試時建議強調與避免的說法

### 建議強調

- 「我們不是只用一張 XAI 圖，而是建立 feature、representation、behavior 三層 evidence chain。」
- 「Thrombin 是測試 target，不代表模型是 thrombin-only；我們的 rule-based validation 聚焦在 general protein-site biology。」
- 「SHAP 顯示 scorer 使用 surface exposure、charge、arginine 等合理 features。」
- 「Contact-aware attention 的 negative result 是重要限制，代表 attention 不應被過度解釋成 contact map。」
- 「E2E controls 顯示模型非隨機，但也揭露 false-positive risk，這是下一階段改進方向。」

### 避免過度宣稱

- 不要說「attention 證明 contact residues 驅動生成」。
- 不要說「t-SNE 證明 thrombin aptamer 被完美分群」。
- 不要說「KD correlation 等於 wet-lab validation」。
- 不要把 GC content 或 G4 當成主要解釋核心。
- 不要說模型已經完全理解 binding mechanism；應說模型呈現可檢查且部分符合生物邏輯的 behavior。
