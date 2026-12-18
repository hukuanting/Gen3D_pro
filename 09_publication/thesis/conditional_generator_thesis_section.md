# 條件式生成模型

## 生物意義與研究目標

適體（aptamer）設計的核心問題，是在給定蛋白質結合位點的三維結構與局部物理化學環境後，產生能與該位點形成穩定且具選擇性作用的 DNA 序列。傳統序列生成若只學習適體語言分布，模型只能產生「像適體」的序列，卻無法保證該序列對特定蛋白質表面具有結合偏好。因此，本研究將生成問題定義為條件式序列生成：以蛋白質結合位點作為條件變數，學習條件分布 \(p_\theta(y \mid s)\)，其中 \(s\) 表示目標蛋白質位點，\(y=(y_1,\ldots,y_L)\) 表示 DNA 適體序列。

在生物物理意義上，條件 \(s\) 並非單一蛋白質名稱或分類標籤，而是由結合位點附近胺基酸殘基的節點特徵、ESM 蛋白質語言模型特徵、三維座標、邊特徵與接觸幾何所構成的 site graph。此設計使生成器能根據正電荷比例、疏水性、芳香性、表面曲率、接觸密度、距離分布及序列環境等局部訊息，產生符合該位點形狀與化學特性的候選 DNA 序列。

## 問題形式化

本研究的條件式生成任務可形式化為：

\[
\hat{y} \sim p_\theta(y \mid G_s, L)
\]

其中 \(G_s=(V,E)\) 為蛋白質結合位點圖，\(V\) 為殘基節點集合，\(E\) 為空間鄰近或接觸關係邊集合，\(L\) 為選擇性的目標長度條件。生成器輸出為 DNA token 序列，token vocabulary 包含 `<pad>`、A、C、G、T、N、`<bos>` 與 `<eos>` 共 8 類。訓練時採 teacher forcing，以 `<bos>, y_1,\ldots,y_{L}` 作為輸入，預測 \(y_1,\ldots,y_L,\texttt{<eos>}\)。推論時則從 `<bos>` 開始自回歸抽樣，直到產生 `<eos>` 或達到最大長度。

此問題同時包含三個層次：

1. 無條件 DNA/aptamer 語言建模：學習適體序列的基本語法、長度與鹼基組成。
2. 條件式 site-aware 生成：學習蛋白質結合位點與 DNA 序列之間的條件相依性。
3. 偏好式最佳化：透過 scorer 對候選序列進行 compatibility、specificity 與 validity 評估，再以 preference learning 進一步調整生成器。

## 模型架構

本研究的主要條件式生成器為 site-conditioned autoregressive Transformer decoder。正式 checkpoint `generator_conditional_official_v3` 的生成器約含 5.57M 個可訓練參數，主要超參數如下：token embedding 維度 128、hidden dimension 256、Transformer decoder layers 6、attention heads 8、feed-forward dimension 1024、dropout 0.1、最大序列長度 120、site embedding dimension 256、最多保留 128 個 site nodes。cross-attention 插入於第 2、4、6 層，使模型能在自回歸序列生成過程中反覆查詢蛋白質位點條件。

### 蛋白質位點條件編碼器

條件編碼器沿用已訓練完成的 dual-tower scorer 中的 protein tower，並在生成器訓練期間凍結其參數。蛋白質 site graph 的節點輸入包含 `x_lock` 33 維局部物理化學特徵、`x_esm` 64 維 ESM 特徵與三維座標 `pos`；邊輸入包含 `edge_index` 與 45 維 `edge_attr`。protein tower 先將 lock feature 與經投影的 ESM feature 透過 learnable gate 融合，再經 4 層 E(n)-equivariant message passing。對於 scorer 任務，protein tower 會 mean-pool 成單一 site embedding；對於生成器，本研究使用 dense node embedding：

\[
H_s = [h_1, h_2,\ldots,h_N] \in \mathbb{R}^{N \times 256}
\]

其中 \(N \leq 128\)，不足處以 mask 標記。此 multi-token condition 讓 decoder 不只接收一個壓縮向量，而能對不同殘基節點做 cross-attention，保留局部幾何與空間異質性。

### 自回歸 DNA decoder

DNA decoder 將輸入 token 經 embedding 與 linear projection 轉為 hidden dimension 256。每個 decoder layer 採 pre-layer normalization，包含三個主要區塊：causal self-attention、site cross-attention 與 feed-forward network。causal self-attention 限制第 \(t\) 個位置只能使用 \(y_{<t}\) 的資訊；site cross-attention 則以 DNA hidden states 作 query，以蛋白質 site embeddings \(H_s\) 作 key/value：

\[
\mathrm{CrossAttn}(Q_y, K_s, V_s)
\]

因此在每一個生成位置，模型皆可根據已產生的 DNA prefix 與蛋白質位點特徵，估計下一個鹼基的條件機率：

\[
p_\theta(y_t \mid y_{<t}, G_s, L)
= \mathrm{Softmax}(W_o h_t)
\]

### 長度條件

為了控制候選適體長度，模型加入 length conditioning。序列長度以 5 nt 為 bin，從 15 nt 起共 14 個 bins，另以 bin 0 表示未知或無條件。長度 embedding 加到所有 token hidden states 作為全域 bias：

\[
x_t = x_t + e_{\mathrm{len}}(b_L)
\]

推論時若指定目標長度，系統會將目標長度映射為 length bin，並依不同長度 targets 進行 length sweep，以增加候選池對不同設計長度的覆蓋。

## 輸入資料

條件式生成器的訓練樣本由蛋白質 site graph 與對應 DNA/aptamer 序列組成。現有資料中，pretrain metadata 約 173,577 筆 site/sequence rows，finetune per-site metadata 958 筆、420 條唯一 aptamer 序列，其中 717 筆具 Kd 數值。finetune metadata 的主要欄位包含 `graph_path`、`aptamer_sequence_model`、`kd_nm`、`sample_id`、`record_id`、`site_id`、`pure_protein_id`、`dna_chain_id` 與多個 site-level biophysical descriptors。

模型實際訓練 batch 包含：

1. `graph`：由 collator 組成的 batched protein graph，包含 `x_lock`、`x_esm`、`pos`、`edge_index`、`edge_attr` 與 `batch` index。
2. `input_tokens`：自回歸輸入序列，格式為 `<bos>, y_1,\ldots,y_{L}`。
3. `target_tokens`：預測目標，格式為 \(y_1,\ldots,y_L,\texttt{<eos>}\)。
4. `sample_weight`：依資料來源與可選 Kd weighting 產生的樣本權重。
5. `length_bin`：由序列長度映射出的條件 bin。

在資料清理上，DNA 序列會轉為大寫，U 會轉成 T，非 A/C/G/T 的字元會轉為 N。正式條件式訓練採 `sequence_view="full"`，也就是保留完整適體序列，不進行 primer trimming。

## 輸出與候選序列產生

模型訓練輸出為每個位置對 8 個 vocabulary tokens 的 logits：

\[
Z \in \mathbb{R}^{B \times T \times 8}
\]

推論時輸出為 DNA 序列候選集合。系統先從 `<bos>` 開始，依序抽樣下一個 token，並在遇到 `<eos>` 時停止。正式設定使用 temperature 0.8、top-k 4、top-p 0.95 與 repetition penalty 1.1。候選生成後會解碼為 A/C/G/T/N 字串，空序列與重複序列會被過濾；design pipeline 進一步依使用者指定的最小與最大長度進行篩選。

為增加多樣性，`generate_diverse` 會掃描多組 sampling hyperparameters：temperature \((0.85,1.0,1.15,1.3,1.45)\)、top-p \((0.92,0.97,1.0)\)、top-k \((0,4,8)\)，再合併去重。若指定長度範圍，系統會以 5 nt 為間距產生多個 target lengths，對每個 length bin 生成部分候選，形成較均勻的長度分布。

## 訓練策略

本研究採三階段訓練策略。

第一階段為無條件 DNA/aptamer language model pretraining。此階段不輸入 site embedding，即 \(p_\theta(y)\)，讓 decoder 先學習 DNA 適體序列的基本語言分布。正式 LM checkpoint `generator_lm_official_v3` 使用 120 epochs、batch size 48、gradient accumulation 2、learning rate \(2\times10^{-4}\)、weight decay 0.02、label smoothing 0.02、EMA decay 0.999，並使用 reverse-complement、substitution 與 random crop 等資料增強。最佳 LM validation loss 為 1.4292，perplexity 為 4.1755。

第二階段為條件式 finetuning。此階段從 LM checkpoint 初始化 decoder，加入凍結 site encoder 產生的 multi-token protein site condition，學習 \(p_\theta(y\mid G_s,L)\)。正式條件式 checkpoint `generator_conditional_official_v3` 使用 200 epochs、batch size 16、gradient accumulation 2、learning rate \(2.5\times10^{-5}\)、weight decay 0.01、warmup ratio 0.08、min learning-rate ratio 0.08、max grad norm 1.0、EMA decay 0.999。訓練集由 finetune rows 與 pretrain graph rows 混合而成，pretrain rows 的權重從 0.2 線性下降至 0.05；最後 20 個 epochs 僅使用 finetune rows，使模型更貼近真實 aptamer 設計資料。驗證集固定由 finetune rows 建立，避免 pretrain graph rows 影響條件式生成評估。

第三階段為 DPO preference refinement。系統先以條件式生成器對每個 site 產生候選，再由 scorer 依 compatibility、specificity、validity 與 GC constraint 建立 winner/loser preference pairs。正式 DPO preferences 包含 320 個 sites 與 20,480 對 winner/loser。DPO checkpoint `generator_dpo_official_v4` 使用 reward mode `scorer_specificity_validity`、\(\beta=0.05\)、learning rate \(5\times10^{-7}\)、batch size 12、gradient accumulation 4、soft labels、20th percentile reward-gap filtering 與 KL regularization 0.1。此階段的目的不是重新學習 DNA 語言，而是使模型相對於 frozen reference 更偏好 scorer 評分較高且具專一性的候選序列。

## 損失函數

### 自回歸負對數概似

主要訓練目標為 token-level cross entropy，忽略 `<pad>` token，並可加入 label smoothing：

\[
\mathcal{L}_{\mathrm{NLL}}
= -\frac{1}{B}\sum_{i=1}^{B}w_i
\frac{1}{|M_i|}
\sum_{t \in M_i}
\log p_\theta(y_{i,t}\mid y_{i,<t},G_i,L_i)
\]

其中 \(M_i\) 為非 padding token 集合，\(w_i\) 為 sample weight。程式中先計算每條序列的平均 token loss，再乘上 sample weight 後取 batch mean。

### 結構與可開發性正則化

條件式 finetuning 另加入 GC range regularization。模型先取 logits 的 argmax 形成暫定序列，計算 G/C 比例；若 GC fraction 低於 0.30 或高於 0.75，則依超出量給予懲罰：

\[
\mathcal{L}_{\mathrm{GC}}
= \max(0,0.30-\mathrm{GC})
+ \max(0,\mathrm{GC}-0.75)
\]

正式條件式 checkpoint 設 \(\lambda_{\mathrm{struct}}=0.02\)。此正則化並非直接模擬三維折疊能量，而是以 GC 比例作為一個簡單的序列結構與可合成性 proxy，避免模型產生極端鹼基組成的序列。

### R-Drop 一致性正則化

為降低 dropout 造成的預測不穩定，本研究在條件式 finetuning 中使用 R-Drop。對同一 batch 執行兩次 stochastic forward，得到 logits \(Z^{(1)}\) 與 \(Z^{(2)}\)，並計算兩者機率分布的對稱 KL divergence：

\[
\mathcal{L}_{\mathrm{RDrop}}
= \frac{1}{2}
\left[
D_{\mathrm{KL}}(p^{(1)}\Vert p^{(2)})
+D_{\mathrm{KL}}(p^{(2)}\Vert p^{(1)})
\right]
\]

padding positions 會被 mask 掉。正式條件式 checkpoint 設 \(\lambda_{\mathrm{RDrop}}=0.05\)。

### Specificity regularization

條件式 finetuning 可透過 frozen scorer 計算 off-target penalty。模型對目前 batch 產生 argmax sequence，scorer 分別評估 target site 與 hard negative/off-target sites 的 compatibility。若 off-target compatibility 高於 target compatibility，則提高該樣本的 loss weight：

\[
w_i' = w_i \left(1 + \lambda_{\mathrm{spec}} \cdot \max(0, C_{\mathrm{off}} - C_{\mathrm{target}})\right)
\]

正式條件式 checkpoint 設 \(\lambda_{\mathrm{spec}}=0.35\)，最多使用 4 個 off-target graphs。此設計使模型不只追求與目標位點相容，也降低對其他位點的非專一性。

### DPO loss

DPO 階段對每個 preference pair \((y^+,y^-)\) 計算 policy model 與 frozen reference model 的 log-probability 差：

\[
\Delta =
\left[\log \pi_\theta(y^+|s)-\log \pi_{\mathrm{ref}}(y^+|s)\right]
-
\left[\log \pi_\theta(y^-|s)-\log \pi_{\mathrm{ref}}(y^-|s)\right]
\]

DPO loss 為：

\[
\mathcal{L}_{\mathrm{DPO}}
= -\log \sigma(\beta \Delta)
\]

若啟用 soft labels，loss 會依 reward gap 正規化加權，使高信心 preference pair 對模型更新有較大影響。正式 DPO 另加入 KL regularization，以限制 policy 過度偏離 reference：

\[
\mathcal{L}
= \mathcal{L}_{\mathrm{DPO}}
+ \lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL-ref}}
\]

## 評估與候選排序

生成器本身以 validation loss、perplexity、sequence validity、unique fraction、distinct-1、distinct-2、平均/中位長度等指標評估序列品質。條件式 checkpoint 最佳 composite model 的 validation loss 為 1.0947、perplexity 為 2.9884、sequence validity 為 1.0、unique fraction 為 1.0、scorer compatibility mean 為 2.7086、specificity mean 為 2.5841。若以最佳 validation loss checkpoint 觀察，validation loss 為 1.0657、perplexity 為 2.9029、sequence validity 為 0.9844。

在實際設計流程中，候選序列會再由 frozen scorer 重新評分。單一 site 模式下，排序以 compatibility score 為主；若存在 off-target sites，則計算 specificity margin：

\[
\mathrm{margin}=C_{\mathrm{target}}-C_{\mathrm{offtarget,max}}
\]

並以 ranking score 作排序依據。若啟用 developability penalty，最終分數會扣除 GC 偏離與 homopolymer 過長造成的懲罰。多 site 模式下，系統會對所有 sites 共同評分，使用最低 compatibility 與平均 compatibility 組合：

\[
\mathrm{all\_site\_score}
=0.7\cdot \min_j C_j + 0.3\cdot \mathrm{mean}_j C_j
\]

此設計偏好能跨多個指定 site 維持穩定相容性的序列，而非只對單一 site 有極端高分。

## 風險與偏差分析

本模型的主要風險來自資料來源與 scorer 依賴。首先，finetune dataset 中不同 aptamer 來源、結構預測品質與 Kd 標註可靠度可能不一致；若某些蛋白家族或特定長度序列過度出現，生成器可能學到資料集偏差。第二，條件式訓練使用 frozen scorer/site encoder，若 scorer 對某些表面化學或序列 motif 有系統性誤判，生成器與 DPO 階段會放大該偏差。第三，GC regularization 與 homopolymer penalty 僅是簡化 proxy，不能取代完整二級結構、三維折疊、溶解度、免疫原性或實驗可合成性評估。

此外，程式中 `pos_encoding="rope"` 的設定已存在，模型也建立 RoPE buffer；但目前 decoder layer 使用 PyTorch `MultiheadAttention` 時並未實際將 RoPE rotation 套用到 query/key。因此，若論文需嚴格對齊目前程式，應描述為 causal self-attention decoder，而不要宣稱已完成 RoPE positional encoding。若後續修正程式並將 RoPE 實際注入 attention，則可再更新本章敘述。

## 測試與驗證策略

專案中針對生成器資料、模型與整合流程已有測試，包括 generator dataset/collator、conditional validation 是否使用 multi-token site encoder、DPO preference building、DPO loss with soft labels、KL regularization、結構正則化與 specificity regularization 是否改變訓練 loss、以及 generator rerank loop 等。這些測試確保輸入 tensor shape、site mask、length sweep、preference pairs 與訓練 loss 的基本行為可被重現。

在論文實驗層面，建議額外報告下列驗證：

1. 條件消融：移除 site embedding、改用 pooled site embedding、移除 length conditioning，比較 validity、compatibility 與 specificity。
2. 負樣本專一性：對 target site 與 hard off-target sites 同時計分，分析 specificity margin 分布。
3. 序列可開發性：統計 GC fraction、homopolymer run、G-quadruplex motif count 與長度分布。
4. scorer 依賴檢查：以 docking、AlphaFold/結構複合物預測或外部實驗資料抽樣驗證 top candidates。

## 設計合理性

本架構的合理性來自三個層面。第一，生物上，aptamer 與蛋白質的作用依賴局部結合位點，而非整個蛋白的單一全域 embedding；因此使用 multi-token site representation 可保留殘基層級差異。第二，生成上，自回歸 decoder 適合離散 DNA 序列，可直接最大化觀測序列的 conditional likelihood，訓練穩定且推論時可透過 temperature、top-k、top-p 與長度條件控制多樣性。第三，工程上，先用大量序列做 language pretraining，再以少量高價值 site-aptamer pairs 做 conditional finetuning，能降低 finetune 資料不足造成的 overfitting；DPO 則將 scorer 對 compatibility 與 specificity 的偏好轉為生成器的更新方向。

## 替代設計比較

專案中另實作 site-conditioned discrete diffusion generator，可視為替代生成架構。diffusion 模型使用 7 類 vocabulary（含 `<mask>`），48 個 diffusion steps，將乾淨 DNA 序列依時間步隨機 mask 或替換，再訓練 denoiser 復原原始 token。其模型同樣包含 6 層、8 heads、hidden dimension 256、cross-attention site conditioning、time embedding 與 length embedding，約 6.46M 參數。正式 diffusion checkpoint 的 validation loss 為 0.5904、token accuracy 約 0.7297、sequence validity 為 1.0、scorer compatibility mean 為 3.2440。

與自回歸模型相比，diffusion 生成可並行考慮整段序列，且可使用 classifier-free guidance 強化條件控制；但其 sampling 需要多步反覆 denoising，推論成本較高，且生成長度需事先指定。自回歸模型則訓練目標直觀、可自然使用 `<eos>` 決定序列終止，並已與現有 UI/design pipeline 完整整合。因此本研究以自回歸 site-conditioned Transformer 作為主要條件式生成模型，diffusion 版本則作為替代架構與後續研究方向。

## 程式碼對應

本章內容主要對應以下程式與 artifacts：

- `04_model_training/modeling/models/generator_model.py`：自回歸條件式生成器、cross-attention、sampling、beam search、log-probability。
- `04_model_training/modeling/data/generator_data.py`：DNA tokenization、conditional dataset、collator、length bin。
- `04_model_training/modeling/training/generator_trainer.py`：LM pretraining、conditional finetuning、DPO preference refinement。
- `04_model_training/modeling/losses/generator_losses.py`：NLL、conditional generation loss、DPO loss、GC structural regularization。
- `04_model_training/modeling/models/protein_tower.py`：凍結 site encoder 的 dense node embedding。
- `06_inference/inference/generator_inference.py` 與 `06_inference/inference/design_pipeline.py`：候選生成、length sweep、reranking 與 design pipeline。
- `05_model_output/checkpoints/generator_lm_official_v3`、`05_model_output/checkpoints/generator_conditional_official_v3`、`05_model_output/checkpoints/generator_dpo_official_v4`、`05_model_output/checkpoints/generator_diffusion_official_v1`：正式 checkpoint hyperparameters 與 validation metrics。
