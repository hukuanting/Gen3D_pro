# Section 4.1 Method Model Curves

這裡依照方法學中實際描述的訓練模型/階段整理。每個模型至少附 loss 曲線；有 accuracy log 的模型附 accuracy，沒有 accuracy log 的生成模型則保留原始 history 中可追溯的標準品質指標，不捏造 accuracy。

## Scorer/判別器微調

- 對應方法學：方法學第 3.3 節：dual-tower scorer，並於訓練策略中描述 pretraining/finetuning。
- 資料來源：`checkpoints\finetune_all_official_v6\history.csv`
- Loss 圖：`res_01_scorer_loss_curve.png`
- 指標圖：`res_02_scorer_accuracy_curve.png` (pair accuracy)

![Loss](res_01_scorer_loss_curve.png)

![Metric](res_02_scorer_accuracy_curve.png)

**論文說明文字：** scorer 是本研究中判斷 protein site--aptamer pair 是否相容的判別模型。Loss 曲線用於觀察多任務判別學習是否收斂；pair accuracy 曲線則直接反映模型區分正配對與 hard negative/off-target 配對的能力。

## Generator 第一階段：DNA/aptamer 語言模型預訓練

- 對應方法學：方法學訓練策略：第一階段為無條件 DNA/aptamer language model pretraining。
- 資料來源：`checkpoints\generator_lm_official_v3\history.csv`
- Loss 圖：`res_03_generator_lm_loss_curve.png`
- 指標圖：`res_04_generator_lm_perplexity_curve.png` (perplexity)

![Loss](res_03_generator_lm_loss_curve.png)

![Metric](res_04_generator_lm_perplexity_curve.png)

**論文說明文字：** generator 的第一階段是無條件 DNA/aptamer language model pretraining，用來學習核苷酸序列文法、鹼基組成與常見 motif。此階段 history 未記錄 token accuracy，因此以序列生成論文中更常見的 perplexity 作為 accuracy 的替代品質曲線；perplexity 下降代表下一個 nucleotide token 的不確定性降低。

## Generator 第二階段：蛋白條件式微調

- 對應方法學：方法學訓練策略：第二階段加入 scorer protein tower 的 dense site embeddings，學習 p(y|G_s,L)。
- 資料來源：`checkpoints\generator_conditional_official_v3\history.csv`
- Loss 圖：`res_05_generator_conditional_loss_curve.png`
- 指標圖：`res_06_generator_conditional_perplexity_curve.png` (perplexity)

![Loss](res_05_generator_conditional_loss_curve.png)

![Metric](res_06_generator_conditional_perplexity_curve.png)

**論文說明文字：** conditional generator 是本論文主要生成模型，接收 protein site embeddings 並自回歸產生 aptamer 序列。Loss 曲線反映條件式 next-token prediction 的收斂狀態；此 checkpoint 未記錄 token accuracy，因此以 validation perplexity 作為序列生成品質曲線，說明模型在驗證資料上的生成不確定性是否下降。

## Generator 第三階段：DPO 偏好式微調

- 對應方法學：方法學訓練策略：第三階段使用 scorer 建立 winner--loser preference pairs，進行 DPO reward refinement。
- 資料來源：`checkpoints\generator_dpo_official_v4\history.csv`
- Loss 圖：`res_07_generator_dpo_loss_curve.png`
- 指標圖：`res_08_generator_dpo_kl_curve.png` (KL divergence)

![Loss](res_07_generator_dpo_loss_curve.png)

![Metric](res_08_generator_dpo_kl_curve.png)

**論文說明文字：** DPO refinement 用於將 scorer 對 compatibility、specificity 與 validity 的偏好轉換為 generator 更新方向。DPO 不是分類任務，因此沒有 accuracy；此處附上 DPO loss 與 KL divergence，用於檢查偏好式更新是否逐步收斂且沒有過度偏離 reference model。

## 備用：Diffusion 生成器

- 對應方法學：備用模型：目前方法學主體未把 diffusion 列為主要 generator；若論文後續補入 diffusion 訓練，才建議放入正文。
- 資料來源：`checkpoints\generator_diffusion_official_v1\history.csv`
- Loss 圖：`res_09_diffusion_generator_loss_curve.png`
- 指標圖：`res_10_diffusion_generator_token_accuracy_curve.png` (token accuracy)

![Loss](res_09_diffusion_generator_loss_curve.png)

![Metric](res_10_diffusion_generator_token_accuracy_curve.png)

**論文說明文字：** 本專案另有 diffusion generator checkpoint，且其 history 含 token accuracy。但目前方法學主體描述的是 autoregressive Transformer generator；除非第三章補寫 diffusion 模型，否則建議將此圖作為備用材料而非正文主圖。
