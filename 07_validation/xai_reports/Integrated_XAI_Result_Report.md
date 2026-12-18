# Integrated XAI Result Report

> 本報告已依照最新核心問題重新整理：條件式生成 XAI 的重點不是「為什麼分數高」，而是「蛋白質表面的哪些結構與化學性質，驅動 DNA 序列中每一個鹼基的選擇」。  
> 報告採用類似 PPT 的圖文架構，目標是讓非 AI 背景教授能快速理解模型到底學到了什麼、哪些證據支持、哪些地方仍需後續驗證。

---

## Slide 1. 核心問題重新定義

**我們現在真正要解釋的問題**

條件式生成器的 XAI 不應只回答：

```text
為什麼這條候選序列的相容性分數比較高？
```

更重要的是回答：

```text
蛋白質表面的哪些結構或化學性質，
讓模型在 DNA 序列的第 1、2、3、... 個位置選擇 A/C/G/T？
```

**Biological interpretation**

Aptamer 不是憑空產生的序列。若模型真的理解 protein-aptamer interaction，它應該能把蛋白質表面的資訊，例如正電荷、暴露程度、局部幾何、芳香族殘基、口袋形狀，轉換成 DNA 鹼基選擇的偏好。

**AI / algorithm interpretation**

這是一個條件式生成問題，不只是 regression 或 ranking 問題。XAI 要追蹤的是：

```text
protein site graph
  -> frozen Protein Tower / site encoder
  -> site embedding
  -> generator cross-attention
  -> token-by-token DNA generation
  -> candidate sequence
```

**可驗證假說**

若 protein conditioning 有效，則某些 DNA 位置的鹼基選擇會受到特定蛋白質殘基或表面性質影響；若沒有，生成器可能主要依賴 DNA language-model prior，例如偏好 G/T-rich 序列。

---

## Slide 2. 整條因果鏈要透明化

```text
蛋白質 binding site graph
  節點：殘基特徵 x_lock、ESM embedding、幾何與化學特徵
  邊：殘基空間鄰近關係
        |
        v
Protein Tower / site encoder
  將蛋白質表面壓縮為 site embedding
        |
        v
Generator cross-attention
  每產生一個 DNA token 時，讀取 site embedding / protein context
        |
        v
DNA token generation
  逐位決定 A/C/G/T
        |
        v
candidate aptamer sequence
```

**為什麼重要**

如果只看最後分數，我們只能說「模型喜歡這條序列」。但教授真正會問的是：模型為什麼這樣設計？哪個蛋白質表面訊號導致哪個 DNA 鹼基被選出？這才是生成式模型可解釋性的核心。

**預期 insight**

理想情況下，我們可以對每一條候選序列輸出類似以下報告：

| DNA 位置 | 鹼基 | 最主導蛋白質殘基 | 殘基性質 | 解釋 |
|---:|---|---|---|---|
| 1 | G | R12, R11 | 正電 / 鹼性 | 可能與 DNA phosphate backbone 或 G-rich motif 偏好相關 |
| 2 | T | R12, R4 | 表面暴露 | 此位置受到較集中的 protein conditioning |
| 3 | G | R12, R19 | 正電 / 可接觸 | G 的生成可能與特定表面區域有關 |

---

## Slide 3. 本次新增：Conditional Generation XAI

**新增腳本**

```bash
python XAI/conditional_generation_xai.py
```

**輸出資料夾**

```text
XAI/outputs/conditional_generation_xai/
```

**這個分析在做什麼**

它讀取既有 generator cross-attention artifacts，將 attention 依照 DNA 位置與鹼基種類 A/C/G/T 分組，回答：

1. 每個 DNA 位置最關注哪些蛋白質殘基？
2. 產生 A/C/G/T 時，注意力分布是否不同？
3. 哪些位置的 protein conditioning 比較集中？
4. 目前 G/T-rich bias 比較像 protein-conditioned signal，還是 sequence prior？

**目前輸出**

| 項目 | 數值 |
|---|---:|
| 分析序列數 | 5 |
| DNA 位置總數 | 150 |
| 蛋白質殘基數 | 19 |
| 平均 attention entropy | 0.995 |
| 最集中的 DNA 位置 | 第 2 位 |
| 最集中的位置鹼基 | T |
| 最強 base-type signal | G |

**重要解讀**

平均 entropy 接近 1，代表目前 attention 分布相當廣，不是非常尖銳地集中在少數殘基上。因此現階段比較適合說「generator 有讀取廣義 protein-site context」，還不能說「某個殘基直接造成某個鹼基被生成」。

---

## Slide 4. Cross-Attention 不是答案本身，而是入口

![Base-type attention profiles](outputs/conditional_generation_xai/figures/base_type_attention_profiles.png)

**圖在做什麼**

這張圖把生成出來的 DNA 鹼基依照 A/C/G/T 分組，分別計算每一類鹼基平均最常注意到哪些蛋白質殘基。

**Biological interpretation**

如果 G 鹼基特別注意正電或可接觸的殘基，例如 Lys/Arg-rich surface patch，可能表示模型把蛋白質表面電性轉換成 G-rich aptamer pattern。若 A/C/G/T 的注意力 profile 幾乎一樣，則代表 base choice 可能更受 DNA prior 影響。

**目前 observation summary**

| 鹼基 | top attended residues | 位置數 |
|---|---|---:|
| A | R12, R11, R19, R4, R5 | 32 |
| C | R12, R11, R19, R4, R5 | 18 |
| G | R12, R11, R19, R4, R5 | 45 |
| T | R12, R11, R4, R5, R19 | 55 |

**結果解釋**

四種鹼基的 top residues 高度重疊，表示目前 artifact 中，cross-attention 比較像「共享的 site-level conditioning」，而不是清楚區分 A/C/G/T 的 residue-specific rule。

---

## Slide 5. 每個鹼基位置受到哪個殘基主導？

![Per-base strongest residue conditioning](outputs/conditional_generation_xai/figures/per_base_top_attention.png)

**圖在做什麼**

這張圖以 DNA 位置為 x 軸，顯示每個位置最強的 protein-residue attention 權重。它回答：

```text
產生第 i 個鹼基時，哪個蛋白質殘基是模型最主要讀取的 context？
```

**AI / algorithm interpretation**

這不是 causal attribution，而是 information routing。也就是說，它顯示 generator 在計算該 token 的 logits 時，資訊主要流向哪些 protein residues。

**Biological insight**

若某些位置反覆由同一批 residues 主導，可以把它們視為候選 conditioning residues，後續再用 residue ablation 或 counterfactual 來驗證是否真的影響鹼基選擇。

**目前 observation summary**

R12、R11、R19、R4、R5 在多種鹼基與位置中反覆出現，代表這些殘基可能是目前 protein context 的主要資訊來源，但還不能直接稱為 binding hotspot。

---

## Slide 6. 哪些 DNA 位置最受蛋白質條件限制？

![Attention entropy by position](outputs/conditional_generation_xai/figures/conditioning_entropy_by_position.png)

**圖在做什麼**

Attention entropy 衡量注意力分布是否集中：

```text
entropy 低：該 DNA 位置主要讀取少數蛋白質殘基
entropy 高：該 DNA 位置平均讀取許多殘基
```

**為什麼重要**

在 aptamer 生成中，不是每個位置都一定同等重要。某些鹼基可能承擔直接接觸、結構穩定或 motif 形成的角色，因此更應該受到 protein conditioning 約束。

**目前結果**

平均 entropy = 0.995，代表目前大部分位置的 attention 分布偏廣。第 2 位 T 是相對最集中的位置，但整體仍屬 broad conditioning。

**可驗證 hypothesis**

若未來 residue ablation 顯示第 2 位 T 的機率對 R12/R11 遮蔽特別敏感，才能更有力地說該位置由這些 residues 驅動。

---

## Slide 7. Attention Rollout 的正確使用與修正

**使用者提出的重點是正確的：單層 attention 不足以解釋整個 transformer。**

但要注意：generator 的 cross-attention 通常是：

```text
[DNA positions] x [protein residues]
```

它不是 protein-residue 對 protein-residue 的方陣，因此不能直接套用標準 self-attention rollout 的 identity residual matrix multiplication。

**本專案目前採用的務實版本**

1. 跨 head 平均或加權 aggregation
2. 跨 layer 統合 cross-attention
3. 依 DNA position 計算 top residues
4. 依 base type A/C/G/T 分組
5. 用 entropy 評估 conditioning 是否集中

**下一階段正確加強方式**

| 方法 | 目的 |
|---|---|
| residue ablation | 驗證某殘基被遮蔽後，特定 DNA token 機率是否下降 |
| null embedding generation | 區分 protein conditioning 與 DNA LM prior |
| gradient x attention | 結合 attention 與 logit gradient，提高因果相關性 |
| DPO token log-ratio | 看 DPO 對每個 token 施加的偏好壓力 |

---

## Slide 8. 條件介入實驗：最關鍵的下一步

**為什麼單看 attention 不夠**

Attention 只能說模型「看了哪裡」，不能證明「哪裡造成 token 被選出」。所以要做主動干預。

**2-A. Residue ablation**

```text
固定已生成序列與目標 DNA 位置
逐一遮蔽蛋白質殘基
觀察該位置原本鹼基的生成機率是否下降
```

**能回答什麼**

```text
如果遮蔽 R12 後，第 2 位 T 的機率大幅下降，
表示 R12 對第 2 位 T 的選擇具有模型層面的因果影響。
```

**2-B. Conditioned vs null-site generation**

```text
conditioned: 使用真實 site embedding 生成序列
unconditioned: 使用 zero / null embedding 生成序列
```

**能驗證什麼 hypothesis**

若 conditioned 與 null-generated 序列差異很小，表示 generator 主要依賴 DNA prior。若差異集中在某些位置，而且這些位置對應 attention peak，才表示蛋白質條件真的改變了鹼基選擇。

---

## Slide 9. Site Embedding Probing：Generator 到底收到什麼蛋白質資訊？

**核心問題**

Generator 唯一能讀到的蛋白質條件是 site embedding。因此我們必須知道 embedding 是否真的保留了生物物理資訊。

**建議分析**

| Probe label | Biological meaning |
|---|---|
| 平均 charge | DNA backbone 與正電表面的 electrostatic interaction |
| 平均 SASA / surface exposure | binding site 是否可接觸 |
| hydrophobicity | 局部疏水/堆疊環境 |
| aromaticity | 可能與 base stacking 或 π interaction 相關 |
| curvature / planarity | 表面形狀是否適合 aptamer 接觸 |

**AI interpretation**

使用 Ridge / linear probe 從 site embedding 預測上述 property。若 R² 高，表示 embedding 有保留該性質；若 R² 低，generator 很可能無法利用該性質。

**預期 insight**

```text
site embedding 編碼：電荷 > 曲率 > SASA > 疏水性
```

這種排序能告訴教授：模型的條件輸入主要理解哪一類蛋白質表面訊號。

---

## Slide 10. DPO 訓練改變了什麼？

**目前問題**

系統有 DPO 階段，但 DPO 如何改變 generator 的 token-level 行為仍不透明。

**應新增的分析**

1. DPO 前後，對同一個 site embedding 各生成大量序列
2. 比較 base frequency、G/T-rich 程度、長度、多樣性
3. 對每個 token 計算：

```text
log p_policy(token | site, prefix) - log p_reference(token | site, prefix)
```

**Biological interpretation**

如果 DPO 強化 G-rich pattern，要確認它是因為 scorer 偏好真實 aptamer-like motif，還是單純放大資料集中的 G-rich bias。

**目前狀態**

此項尚未完成，需要同時載入 DPO 前 reference generator 與 DPO 後 policy generator checkpoint。

---

## Slide 11. Scorer XAI 仍然重要，但不是生成 XAI 的全部

![Feature attribution grouped](outputs/advanced_xai_analysis/figures/feature_attribution_grouped.png)

**圖在做什麼**

這張圖解釋 scorer 的 compatibility / Kd-related behavior：哪些 protein-site features 對模型分數影響最大。

**Top features**

| Rank | Feature | Mean absolute attribution |
|---:|---|---:|
| 1 | Surface Exposure | 0.916 |
| 2 | Charge | 0.530 |
| 3 | B-factor | 0.462 |
| 4 | AA_ARG | 0.210 |
| 5 | Density | 0.147 |

**Biological insight**

Surface exposure、charge、Arginine、density 都符合 nucleic-acid binding surface 的直覺。這支持 scorer 不是只看任意 pattern，而是會使用可解釋的表面化學與幾何訊號。

**與生成 XAI 的關係**

Scorer XAI 告訴我們「什麼特徵讓候選序列被評為好」。Generator XAI 則要進一步回答「這些特徵是否驅動 DNA 鹼基被生成」。兩者必須分開解讀。

---

## Slide 12. Kd Prediction Behavior：模型是否學到 affinity signal？

![Kd calibration reliability](outputs/advanced_xai_analysis/figures/kd_calibration_reliability.png)

**結果摘要**

| Metric | Value |
|---|---:|
| Valid Kd rows | 717 |
| Pearson vs log10(Kd) | 0.551 |
| Spearman vs log10(Kd) | 0.563 |
| Calibration slope | 1.302 |
| Calibration intercept | 1.141 |

**Biological interpretation**

Kd 是 binding affinity 的指標。模型與 experimental log10(Kd) 有中等程度相關，代表它確實捕捉到 affinity-related signal，但還不能視為精準物理量測。

**AI interpretation**

Spearman 0.563 表示模型對相對排序有一定能力。對 aptamer candidate prioritization 來說，ranking 往往比絕對 Kd calibration 更重要。

---

## Slide 13. Embedding Analysis：interaction signal 存在哪裡？

![Embedding modality comparison](outputs/advanced_xai_analysis/figures/embedding_modality_comparison.png)

**結果摘要**

| Embedding | KNN Pearson | KNN Spearman | MAE log10(Kd) |
|---|---:|---:|---:|
| site_emb | 0.444 | 0.417 | 0.769 |
| dna_emb | 0.495 | 0.447 | 0.748 |
| joint_emb | 0.517 | 0.480 | 0.730 |

**解釋**

joint embedding 表現最好，代表 binding affinity 不是單靠 protein 或 DNA 任一方，而是兩者交互作用後的 representation 最有資訊。

**Biological insight**

這符合 protein-aptamer interaction 的本質：aptamer binding 是蛋白質表面與 DNA 序列/結構共同決定的，不是單一分子屬性。

---

## Slide 14. DNA Latent Space：模型是否整理出序列語意？

![Latent space clusters](outputs/advanced_xai_analysis/figures/latent_space_clusters.png)

**結果摘要**

| Metric | Value |
|---|---:|
| Samples | 958 |
| Clusters | 6 |
| Silhouette | 0.295 |

**Biological interpretation**

DNA latent space 有一定 cluster structure，可能與 target family、sequence composition、G-rich motif 或 affinity range 有關。

**限制**

Cluster 不是生物機制證明。必須搭配 target labels、sequence similarity split、motif controls 才能確認不是資料集偏差。

---

## Slide 15. Protein Property Correlation：模型輸出與表面性質是否有關？

![Biological property correlation](outputs/advanced_xai_analysis/figures/biological_property_correlation.png)

**結果摘要**

| Feature | Output | Spearman |
|---|---|---:|
| b_factor_norm_mean | model_kd_raw | -0.204 |
| sasa_norm_mean | model_kd_raw | 0.172 |
| sasa_norm_mean | log10(Kd) | 0.117 |
| charge_mean | model_kd_raw | -0.109 |
| aromaticity_mean | model_kd_raw | 0.094 |

**Biological insight**

SASA、charge、B-factor、aromaticity 都是可能影響 aptamer binding 的蛋白質表面特徵。雖然 correlation 不代表 causation，但它支持模型輸出與可解釋生物物理量有關。

---

## Slide 16. Sequence Property Correlation：檢查 shortcut risk

![Sequence property affinity correlation](outputs/advanced_xai_analysis/figures/sequence_property_affinity_correlation.png)

**結果摘要**

| Sequence feature | Output | Spearman |
|---|---|---:|
| sequence_length | kd_pred_raw | 0.433 |
| G fraction | kd_pred_raw | -0.250 |
| C fraction | kd_pred_raw | 0.228 |
| A fraction | kd_pred_raw | 0.222 |
| G4-like proxy | kd_pred_raw | -0.101 |

**關鍵解讀**

這張圖提醒我們：模型可能受到 sequence length、GC composition 或 G-rich motif 影響。這不一定是錯，因為很多 aptamer 確實有 motif；但若過度依賴這些特徵，就可能變成 shortcut。

**必做控制**

1. length-matched shuffled controls
2. GC-matched shuffled controls
3. motif-destroyed controls
4. target-swap controls
5. conditioned vs null embedding generation

---

## Slide 17. Residue-Level XAI：哪些殘基影響 scorer？

![Top residues integrated gradients](outputs/residue_level_xai_smoke/figures/top_residues_integrated_gradients.png)

**Smoke-test example**

| Field | Value |
|---|---|
| Sample ID | LIT__P11140_101_DNA_COMPLEX__S2 |
| Baseline compatibility | 5.9257 |
| Baseline Kd proxy | 0.3434 |
| Top residues | B:48, B:46, R59, R58, B:47 |
| Top x_lock features | Surface Exposure, Planarity, Linearity, B-factor, Density |

**Biological interpretation**

這些殘基是 scorer 認為對該 protein-site / aptamer pair 重要的位置，可視為 model-predicted hotspot candidates。

**注意**

這解釋的是 scorer 的相容性判斷，不等同於 generator 逐位選鹼基的原因。

---

## Slide 18. Occlusion：從觀察變成介入

![Top residues occlusion](outputs/residue_level_xai_smoke/figures/top_residues_occlusion.png)

**在做什麼**

把單一殘基的輸入特徵遮蔽，觀察 compatibility score 是否下降。

**目前結果**

```text
largest occlusion drop = 0.0966
```

**為什麼重要**

Occlusion 比單純 attribution 更接近 causal test。若遮蔽某個殘基後模型分數下降，表示模型確實依賴該殘基資訊。

**與生成 XAI 的下一步連接**

目前 occlusion 是對 scorer score 做的。下一步要改成對 generator token probability 做 residue ablation，才能回答「這個殘基是否驅動第 i 個鹼基」。

---

## Slide 19. Counterfactual Residue Swap：產生可實驗驗證的突變假說

![Counterfactual residue swap](outputs/residue_level_xai_smoke/figures/counterfactual_residue_swap_heatmap.png)

**在做什麼**

模擬改變殘基 amino-acid identity one-hot，觀察 scorer compatibility score 的變化。

**目前結果**

```text
best counterfactual gain = 0.1771
```

**Biological interpretation**

這可以幫助提出突變假說，例如哪些位置若變成帶正電或特定類型殘基，模型預期 binding compatibility 會上升。

**限制**

這不是真實 protein mutation free energy，因為它沒有重建 side-chain geometry、蛋白質折疊或局部結構鬆弛。它是 hypothesis generator，不是 wet-lab 結論。

---

## Slide 20. Reliability / Uncertainty：哪些預測比較可信？

![Embedding uncertainty proxy](outputs/advanced_xai_analysis/figures/embedding_uncertainty_proxy.png)

**結果摘要**

| Metric | Value |
|---|---:|
| Best modality | joint_emb |
| uncertainty proxy vs residual Spearman | 0.309 |

**解釋**

若一個 candidate 在 embedding space 的鄰居 Kd 分散很大，代表類似樣本本身就沒有一致 affinity pattern，模型預測也較可能不穩定。

**Biological relevance**

這能幫助 wet-lab prioritization：優先挑高分且低不確定性的 candidate，而不是只看最高分。

---

## Slide 21. GNNExplainer 為什麼不作為主要證據？

**嘗試結果**

PyG GNNExplainer 已測試，但目前不適合作為主證據。

**原因**

本專案的 Protein Tower 是 custom EGNN，不是標準 PyG MessagePassing stack。PyG GNNExplainer 的 node/edge mask 機制無法穩定掛到這個架構上。

**決策**

目前 residue-level evidence 以以下方法為主：

1. Integrated Gradients
2. Saliency
3. Residue occlusion
4. Counterfactual residue scan

**報告時的說法**

我們不是忽略 GNNExplainer，而是基於模型架構相容性，選擇更穩定且可重現的方法。

---

## Slide 22. 目前最重要的結論

**已支持的結論**

1. Scorer 會使用 surface exposure、charge、B-factor、Arginine、density 等具生物意義的 protein-site features。
2. Kd-related output 與 experimental log10(Kd) 有中等相關，表示模型具有 affinity-informative signal。
3. Joint protein-DNA embedding 比單獨 protein 或 DNA embedding 更能反映 affinity neighborhood。
4. Residue-level IG / occlusion / counterfactual 能產生 model-predicted hotspot hypotheses。
5. Generator cross-attention 顯示模型確實讀取 protein-site context，但目前較像 broad conditioning，不是直接 contact map。

**尚不能過度宣稱的結論**

1. 不能說 attention peak 就是真實接觸殘基。
2. 不能說 G/T-rich sequence 一定是蛋白質表面造成，還需 null embedding 與 DPO 對照。
3. 不能說 counterfactual residue swap 等同真實突變實驗。
4. 不能說模型已能精準預測絕對 Kd。

---

## Slide 23. 下一階段最有說服力的 XAI 實作順序

| 優先順序 | 分析 | 回答的核心問題 |
|---:|---|---|
| 1 | generator residue ablation | 哪些蛋白質殘基真的改變第 i 個 DNA 鹼基的機率？ |
| 2 | conditioned vs null embedding | 生成序列有多少來自蛋白質條件，而非 DNA prior？ |
| 3 | base-type attention + protein property mapping | 生成 G/T/A/C 時是否偏好不同表面化學性質？ |
| 4 | site embedding linear probing | Generator 接收到的 embedding 是否保留 charge/SASA/curvature？ |
| 5 | DPO before/after distribution | DPO 強化了哪些序列偏好？ |
| 6 | token-level DPO log-ratio | 哪些 DNA 位置受到 DPO 最大偏好壓力？ |

**最終目標**

為每條 candidate sequence 產生一份 token-level explanation report：

```text
序列：GGTGGTGGTTGGTGG

位置  鹼基  主導殘基        殘基性質       attention / ablation evidence
1     G     R12, R11       正電/暴露       attention high, ablation drop high
2     T     R12, R4        暴露/幾何       entropy low, null embedding changes token
3     G     R19, R5        表面可接觸     DPO log-ratio positive
```

---

## Slide 24. 一句話總結

目前的 XAI 已經能證明模型不是完全黑箱：scorer 學到與 protein-aptamer binding 相關的 surface exposure、charge、geometry、Kd-related embedding patterns。  

但對條件式生成而言，最關鍵的新主軸是：我們要從「分數解釋」升級到「逐位鹼基生成解釋」。現有 cross-attention 分析已建立入口，下一步必須加入 residue ablation、null embedding、site embedding probing 與 DPO token attribution，才能更有力地證明蛋白質表面訊號真的驅動 DNA 鹼基選擇。

---

## Slide 25. 口試報告建議講法

**30 秒版本**

> 我們把 XAI 的核心問題重新定義為：不是只問模型為什麼給高分，而是問蛋白質表面的哪些結構與化學性質，讓 generator 在 DNA 的每個位置選擇特定鹼基。現有結果顯示 scorer 確實使用 surface exposure、charge、Arginine、B-factor、density 等具生物意義的特徵，Kd output 也與實驗 Kd 有中等相關。Generator 的 cross-attention 顯示它有讀取 protein-site context，但目前 attention 分布偏廣，因此不能直接當作 contact map。下一步我們會用 residue ablation、null embedding、site embedding probing 與 DPO token attribution，將生成過程從 broad conditioning 推進到可驗證的 token-level causal explanation。

**最適合放進 PPT 的圖**

1. `outputs/conditional_generation_xai/figures/base_type_attention_profiles.png`
2. `outputs/conditional_generation_xai/figures/per_base_top_attention.png`
3. `outputs/conditional_generation_xai/figures/conditioning_entropy_by_position.png`
4. `outputs/advanced_xai_analysis/figures/feature_attribution_grouped.png`
5. `outputs/advanced_xai_analysis/figures/kd_calibration_reliability.png`
6. `outputs/advanced_xai_analysis/figures/embedding_modality_comparison.png`
7. `outputs/residue_level_xai_smoke/figures/top_residues_integrated_gradients.png`
8. `outputs/residue_level_xai_smoke/figures/top_residues_occlusion.png`
9. `outputs/residue_level_xai_smoke/figures/counterfactual_residue_swap_heatmap.png`

