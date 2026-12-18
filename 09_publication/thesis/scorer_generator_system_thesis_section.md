# Scorer-Generator 條件式適體設計模型

## 生物意義與系統定位

本研究的適體設計系統由兩個互補的深度學習模型組成：判別式評分器（discriminator/scorer）與條件式生成器（generator）。scorer 負責判斷一段 DNA 適體序列是否可能與指定蛋白質結合位點相容，並輸出 compatibility score 與 Kd proxy；generator 則在同一個蛋白質結合位點條件下產生新的 DNA 序列候選。兩者共同構成一個「生成－判別－重排序」的設計流程：generator 擴展候選序列空間，scorer 作為 learned discriminator 對候選進行結合相容性、專一性與可開發性篩選。

需要特別說明的是，專案中的 scorer 雖然在功能上扮演 discriminator，但整體訓練流程並不是傳統 GAN 的同步對抗訓練。程式實作採用 staged training：先訓練 dual-tower scorer，使其學會蛋白質位點與 DNA 序列的配對關係；再訓練 site-conditioned generator，使其根據 scorer 的 protein tower embedding 產生候選；最後可用 scorer 建立 winner/loser preference pairs，進行 DPO reward refinement。也就是說，本研究的 discriminator 主要作為評分器、條件編碼器、reranker 與 reward model，而不是與 generator 同步交替更新的 GAN discriminator。

生物上，這樣的拆分符合適體設計的問題本質。蛋白質－核酸結合不是單純的序列生成問題，而是結合位點幾何、電荷分布、氫鍵潛力、疏水/芳香性、DNA 鹼基組成與二級結構傾向共同決定的配對問題。因此，本研究先建立一個能區分正確 site-aptamer pair 與 hard negative pair 的 scorer，再讓 generator 在該 scorer 所學到的位點表示空間中產生可被評分器偏好的序列。

## 問題形式化

整體模型可分為判別式任務與生成式任務。

判別式 scorer 學習下列函數：

\[
f_\phi(G_s, y) \rightarrow 
\left(
C_\phi(G_s,y),
\hat{K}_{d,\phi}(G_s,y),
z_s,
z_y
\right)
\]

其中 \(G_s\) 為蛋白質結合位點圖，\(y\) 為 DNA 適體序列，\(C_\phi\) 為 compatibility logit，\(\hat{K}_{d,\phi}\) 為標準化後的 Kd proxy，\(z_s\) 與 \(z_y\) 分別為 site 與 DNA 的 latent representations。scorer 的目標是讓真實或較可信的 protein-DNA pair 得到較高 compatibility，並讓 hard negative 或 off-target pair 得到較低分數。

生成式 generator 則學習條件分布：

\[
p_\theta(y \mid G_s, L)
= \prod_{t=1}^{T}
p_\theta(y_t \mid y_{<t}, H_s, L)
\]

其中 \(H_s\) 來自 scorer protein tower 的 dense site node embeddings，\(L\) 為可選的長度條件。generator 的目標是在指定蛋白質位點下產生 DNA 序列候選，而 scorer 再對候選集合進行排序：

\[
y^* = \arg\max_{y \in \mathcal{Y}_{gen}}
R(G_s,y)
\]

其中 \(R\) 可為 compatibility score、specificity-aware ranking score，或扣除 developability penalty 後的 final ranking score。

## 整體架構

整體架構包含四個主要模組：

1. Protein site encoder：將蛋白質結合位點圖轉為 site embedding。
2. DNA sequence encoder：將候選適體序列轉為 DNA embedding。
3. Scorer/discriminator heads：根據 site-DNA joint embedding 預測 compatibility、Kd 與結構 proxy。
4. Site-conditioned generator：以 scorer 的 protein tower embedding 為條件，自回歸產生 DNA 序列。

正式 scorer checkpoint `finetune_all_official_v6` 約含 2.27M 個參數，其中 protein tower 約 1.79M、DNA tower 約 0.20M、多任務 heads 約 0.28M。正式 generator checkpoint `generator_conditional_official_v3` 約含 5.57M 個參數。scorer 與 generator 並非單一 shared backbone；它們透過 scorer protein tower 的 site embedding 連接。換言之，scorer 先學出具有結合辨識能力的 protein site representation，generator 再把這個 representation 當成條件訊號。

## Discriminator/Scorer 模型

### Protein Tower

scorer 的 protein tower 是 E(n)-equivariant graph neural network，用於編碼蛋白質結合位點。每個 site graph 的節點對應蛋白質表面或結合區域中的殘基，輸入特徵包含：

- `x_lock`：33 維局部物理化學與結構特徵。
- `x_esm`：64 維 ESM-derived protein language feature。
- `pos`：三維座標。
- `edge_index`：節點間圖連接。
- `edge_attr`：45 維 edge features。

protein tower 先以 learnable ESM gate 融合 `x_lock` 與投影後的 `x_esm`。正式設定中，ESM gate 初始值為 0.5，最大值為 1.0。融合後的節點特徵經 linear projection、LayerNorm、GELU 與 dropout，進入 4 層 equivariant message passing。每層 message passing 使用節點特徵、邊特徵與相對距離平方計算 message，並透過座標更新項維持對三維旋轉與平移的合理歸納偏置。最後，scorer 路徑會對節點做 mean pooling 得到單一 site embedding：

\[
z_s \in \mathbb{R}^{256}
\]

對 generator 而言，protein tower 也提供 dense node embedding：

\[
H_s = [h_1,\ldots,h_N] \in \mathbb{R}^{N \times 256}
\]

其中 \(N\leq128\)。這組 dense embeddings 會作為 generator cross-attention 的 key/value。

### DNA Tower

DNA tower 是 bidirectional Transformer encoder，用於對完整適體序列做判別式表徵學習。其 vocabulary 為 PAD=0、A=1、C=2、G=3、T=4、N=5。正式設定使用 token embedding 64、hidden dimension 64、4 層 Transformer encoder、4 heads、feed-forward dimension 256 與 dropout 0.1。與 generator 不同，scorer 的 DNA tower 不使用 causal mask，因為判別式配對任務需要看到完整序列上下文。

DNA tower 對 token embedding 加入 sinusoidal positional encoding，再經 Transformer encoder。最後透過 learned attention pooling 將 variable-length DNA sequence 匯聚為固定維度 embedding。此外，系統會計算 20 維 handcrafted folding/composition features，例如序列長度、GC fraction、G fraction、poly-base run、G-quadruplex motif proxy、hairpin proxy、自互補性、nearest-neighbor energy proxy 與 dinucleotide entropy。這些 folding features 經小型 MLP 投影為 16 維後與 Transformer pooled embedding 串接，因此 DNA tower 的輸出維度為：

\[
z_y \in \mathbb{R}^{80}
\]

### Scorer Heads

scorer 將 site embedding 與 DNA embedding 串接：

\[
z_{joint} = [z_s;z_y] \in \mathbb{R}^{336}
\]

並接上多任務 heads：

1. Compatibility head：輸出 scalar compatibility logit \(C_\phi(G_s,y)\)，用於區分正配對與負配對。
2. Kd regression head：輸出標準化 \(\log(1+K_d)\) proxy，用於親和力回歸。
3. Structure proxy head：僅由 site embedding 預測 6 維結構 proxy，強化 protein tower 對結合位點幾何與物理特徵的表徵能力。
4. Seq-map projection heads：分別將 site embedding 與 DNA embedding 投影至 128 維 L2-normalized contrastive space，用於 InfoNCE 對齊。

因此 scorer 不只是二元分類器，而是一個 multi-task discriminator。它同時學習配對相容性、親和力趨勢、site 結構特徵與 site-DNA latent alignment。

## Generator 模型

generator 是 site-conditioned autoregressive Transformer decoder。正式 checkpoint 設定為 vocabulary size 8（`<pad>`、A、C、G、T、N、`<bos>`、`<eos>`）、token embedding 128、hidden dimension 256、6 層 decoder、8 heads、feed-forward dimension 1024、dropout 0.1、maximum sequence length 120。cross-attention 出現在第 2、4、6 層。

generator 的輸入為 teacher-forced DNA prefix：

\[
(\texttt{<bos>}, y_1,\ldots,y_{t-1})
\]

以及 scorer protein tower 產生的 dense site embeddings \(H_s\)。decoder 每一層包含 causal self-attention、cross-attention 與 feed-forward network。causal self-attention 保證第 \(t\) 個位置只使用前文；cross-attention 則讓 DNA token hidden state 查詢蛋白質 site node embeddings：

\[
\mathrm{Attn}(Q_y,K_s,V_s)
\]

每個位置輸出 8 類 token logits，對應下一個 DNA token 的條件分布：

\[
p_\theta(y_t \mid y_{<t},H_s,L)
\]

generator 另支援 length conditioning。序列長度以 5 nt 為 bin，從 15 nt 開始共 14 個 bins，bin 0 表示未知或無條件。length embedding 被加到所有 token hidden states 作為全域條件，使模型能在推論時依指定長度範圍產生候選。

## Scorer 與 Generator 的耦合方式

本研究的 scorer-generator coupling 發生在三個階段。

第一，scorer protein tower 作為 generator 的條件編碼器。在 conditional finetuning 與 inference 中，generator 不重新訓練 protein encoder，而是載入已訓練 scorer checkpoint，凍結 dual-tower model，並呼叫 protein tower 的 `encode_dense` 取得 \(H_s\)。這使 generator 的條件空間直接繼承 scorer 已學到的 protein-DNA binding representation。

第二，scorer 作為候選序列的 reranker。generator 產生多條候選 DNA 序列後，`AptamerPredictor` 將同一個 site graph 與每條候選序列組成 pair，輸出 compatibility score 與 Kd proxy。若存在 off-target sites，系統進一步計算 specificity margin：

\[
\mathrm{specificity}
= C_{\mathrm{target}}
- C_{\mathrm{offtarget,max}}
\]

排序時可優先使用 ranking score，而不是單純 target compatibility。

第三，scorer 作為 DPO reward model。DPO 階段先由 generator 產生候選池，再由 scorer 根據 `scorer_specificity_validity` reward mode 選出 winners 與 losers。這些 preference pairs 用於最佳化 generator，使其相對於 frozen reference 更偏好高 scorer reward 的序列。

因此，系統可理解為：

\[
G_s
\xrightarrow{\text{scorer protein tower}}
H_s
\xrightarrow{\text{generator}}
\mathcal{Y}_{gen}
\xrightarrow{\text{scorer/discriminator}}
\mathcal{Y}_{ranked}
\]

## 輸入資料與資料契約

現有資料中，pretrain metadata 包含 173,577 筆 site/sequence rows、8,656 條唯一 DNA 序列；pretrain hard-negative pairs 約 950,274 筆。finetune per-site metadata 包含 958 筆 rows、420 條唯一 aptamer 序列，其中 717 筆具有 Kd 標註，Kd 中位數約 24.9 nM。finetune hard-negative pairs 為 784 筆，negative samples 為 723 筆。DPO preference dataset 包含 20,480 對 winner/loser pairs，來自 320 個 sites。

scorer 的輸入資料分為 positive samples 與 pair samples。positive sample 包含 protein graph、aptamer sequence、folding features、Kd label、structure proxy、nucleotide-level supervision mask 與 supervision flags。pair sample 則包含 anchor site graph、negative site graph、同一條 pair key sequence、negative binding score 與 hard negative type。

generator 的 conditional finetuning sample 包含 protein site graph、`aptamer_sequence_model`、`sample_weight` 與 `length_bin`。DNA 序列會被清理為 A/C/G/T/N，其中 U 轉換為 T，其他非標準字元轉為 N。generator 的 input tokens 為 `<bos>` 加上 DNA prefix，target tokens 為 DNA 序列加 `<eos>`。

重要的是，程式中特別避免將 `dna_*` 幾何張量直接餵給 scorer protein tower。這些 `dna_contact_mask`、`dna_proximity_topk_mask`、`dna_base_valid_mask` 等張量只作為 loss supervision target 使用，不作為 protein encoder 的 forward input。此設計避免模型在訓練時偷看目標 DNA 幾何，維持推論時只需要 protein site graph 與 DNA sequence 的資料契約。

## Scorer 訓練策略與損失函數

### Pretraining

scorer pretraining 使用大量 protein-DNA site pairs 與 hard negatives。每個 batch 同時包含 anchor positive pair 與 negative pair。pretraining loss 由下列項目組成：

1. Positive/negative BCE：positive logit 目標為接近 1，negative logit 目標依 label smoothing 與 negative binding score 軟化。
2. Hardness-aware margin ranking loss：要求 positive logit 高於 negative logit，margin 會隨 epoch warmup，並依 hard negative 分數調整。
3. Site-DNA sequence mapping InfoNCE：將 site projection 與 DNA projection 對齊，並使用 memory bank 增加負樣本。
4. Structure proxy loss：以 Smooth L1 預測 site-level 6 維結構 proxy。
5. Nucleotide attention supervision：以 KL divergence 讓 DNA tower attention 對齊 nucleotide contact/proximity target。
6. Embedding norm regularization：避免 embedding scale 退化為捷徑。

pretraining 的目標是讓 scorer 先建立通用 protein-DNA binding representation，而不是直接針對少量 aptamer 資料過擬合。

### Finetuning

scorer finetuning 分為 stage 1 與 stage 2，也可用 `training_stage="all"` 同時訓練。正式 checkpoint `finetune_all_official_v6` 使用 stage all、80 epochs、learning rate \(8\times10^{-6}\)、weight decay 0.01、batch size 12、AMP、EMA teacher、learnable seq-map temperature、graph augmentation 與 transfer distillation。

stage 1 使用 positive samples，訓練 compatibility positive BCE、Kd regression、structure proxy、seq-map contrastive loss、nucleotide attention supervision 與 representation distillation。其中 Kd regression 對 \(\log(1+K_d)\) 做標準化後使用 Smooth L1 loss：

\[
\tilde{K}_d =
\frac{\log(1+K_d)-\mu}{\sigma}
\]

stage 2 使用 hard-negative pairs，訓練 positive-vs-negative ranking 與 in-batch contrastive matching。對每條 aptamer sequence，模型需要將正確 site 的 compatibility 排在 negative site 之前。hard negative type 包含例如 same protein/PDB 的其他 DNA site 或 adsorption surface 類型，並可用 sampler 權重提高困難樣本比例。

正式 scorer checkpoint 的 validation metrics 為：loss 1.7347、pair accuracy 0.8333、Kd correlation \(r=0.4742\)、Kd MAE 0.4773。這些指標表示 scorer 已具備作為後續 generator reward/reranker 的判別能力。

## Generator 訓練策略與損失函數

### Language Model Pretraining

generator 第一階段為無條件 DNA/aptamer language model pretraining，學習：

\[
p_\theta(y)=\prod_t p_\theta(y_t\mid y_{<t})
\]

此階段不輸入 site embedding，讓 decoder 先學會 DNA 適體序列的基本語法、長度分布與鹼基組成。正式 `generator_lm_official_v3` 使用 120 epochs、learning rate \(2\times10^{-4}\)、batch size 48、gradient accumulation 2、label smoothing 0.02、EMA 0.999，並使用 reverse-complement、substitution 與 random crop 等 augmentation。最佳 validation loss 為 1.4292，perplexity 為 4.1755。

### Conditional Finetuning

第二階段從 LM checkpoint 初始化，加入 scorer protein tower 的 dense site embeddings，學習：

\[
p_\theta(y\mid G_s,L)
\]

正式 `generator_conditional_official_v3` 使用 200 epochs、learning rate \(2.5\times10^{-5}\)、batch size 16、gradient accumulation 2、label smoothing 0.05、EMA 0.999。訓練時混合 finetune graph rows 與 pretrain graph rows，pretrain row weight 由 0.2 線性下降至 0.05，最後 20 epochs 僅使用 finetune rows。這個策略讓模型先保持較廣泛的 protein-DNA 條件分布，再逐漸偏向真實 aptamer 設計資料。

主要 loss 為 autoregressive negative log-likelihood：

\[
\mathcal{L}_{gen}
= -\frac{1}{B}\sum_i w_i
\frac{1}{|M_i|}
\sum_{t\in M_i}
\log p_\theta(y_{i,t}\mid y_{i,<t},H_{s_i},L_i)
\]

其中 \(M_i\) 是非 padding token 集合，\(w_i\) 是 sample weight。條件式 finetuning 另加入三種正則化：

1. GC structural regularization：懲罰 GC fraction 低於 0.30 或高於 0.75 的 argmax sequence，正式權重 \(\lambda_{struct}=0.02\)。
2. R-Drop：對同一 batch 做兩次 stochastic forward，以對稱 KL divergence 使兩次輸出分布一致，正式權重 \(\lambda_{rdrop}=0.05\)。
3. Specificity regularization：用 scorer 比較 target site 與 off-target sites 的 compatibility，若 off-target 分數較高，則提高該樣本 loss weight，正式權重 \(\lambda_{spec}=0.35\)，最多使用 4 個 off-target graphs。

正式 conditional generator 的 composite best metrics 為：validation loss 1.0947、perplexity 2.9884、sequence validity 1.0、unique fraction 1.0、scorer compatibility mean 2.7086、specificity mean 2.5841。若以 best validation loss checkpoint 觀察，validation loss 為 1.0657，perplexity 為 2.9029。

### DPO Reward Refinement

DPO 階段將 scorer 的偏好轉成 generator 的更新訊號。系統先對每個 site 生成候選序列，scorer 依 reward mode `scorer_specificity_validity` 計算 reward。高 reward 候選作為 winner，低 reward 候選作為 loser。DPO loss 為：

\[
\mathcal{L}_{DPO}
= -\log \sigma\left(
\beta
\left[
(\log \pi_\theta(y^+|s)-\log \pi_{ref}(y^+|s))
-
(\log \pi_\theta(y^-|s)-\log \pi_{ref}(y^-|s))
\right]
\right)
\]

正式 `generator_dpo_official_v4` 使用 \(\beta=0.05\)、learning rate \(5\times10^{-7}\)、batch size 12、gradient accumulation 4、soft labels、20th percentile reward-gap filtering 與 KL regularization 0.1。DPO preference dataset 包含 20,480 pairs，reward gap 中位數約 11.06。此階段使 generator 更偏好 scorer 判定為高 compatibility、高 specificity 且 validity 較佳的序列。

## 推論與候選排序流程

在實際設計時，使用者提供 protein-only structure 與可選的 complex/site 定義。`design_pipeline.py` 先建立 target site graphs，再由 `AptamerGenerator` 載入 generator checkpoint 與 scorer checkpoint。generator 呼叫 scorer protein tower 的 `encode_dense` 得到 \(H_s\)，再以 diverse sampling 產生候選。

正式 sampling 預設 temperature 0.8、top-k 4、top-p 0.95、repetition penalty 1.1。為提高多樣性，`generate_diverse` 會掃描多組 temperature、top-p、top-k 組合，再合併去重。若使用者指定最小與最大長度，系統會以 5 nt 為間隔做 length sweep，對多個 length bins 生成候選。

候選序列生成後，會經過以下排序：

1. 清理與去重，移除空序列與含 N 的不合格序列。
2. 依指定長度範圍篩選。
3. scorer 對 target site 和候選序列計算 compatibility score 與 Kd proxy。
4. 若有 off-target sites，計算 offtarget max compatibility 與 specificity margin。
5. 計算 developability penalty，包括 GC 偏離、homopolymer 過長與 G4 motif proxy。
6. 輸出 ranked candidates 與 top candidates。

單一 site 模式下，若沒有 off-target，排序主要依 compatibility score；若有 off-target，排序依 ranking score 或 final ranking score：

\[
R = C_{\mathrm{target}} - C_{\mathrm{offtarget,max}} - \lambda_{dev}P_{dev}
\]

多 site 模式下，系統會計算每條候選在所有 sites 上的 compatibility，並使用：

\[
\mathrm{all\_site\_score}
=0.7\cdot \min_j C_j + 0.3\cdot \mathrm{mean}_j C_j
\]

此分數偏好在所有指定 sites 上都有穩定相容性的序列，而不是只在單一 site 上得高分。

## 風險與偏差分析

此 scorer-generator 系統的第一個風險是 scorer bias amplification。generator 的條件 encoder、reranker 與 DPO reward 都依賴同一個 scorer checkpoint；若 scorer 對某些 motif、長度、GC 區間或蛋白家族有系統性偏差，generator 可能會被推向 scorer 偏好的局部解，而不一定是真實實驗中的最佳適體。

第二個風險是資料來源不均。pretrain dataset 主要來自 protein-DNA 結構資料，finetune dataset 則包含較少但更接近 aptamer 設計任務的 rows。兩者在序列長度、結構品質、Kd 標註與蛋白類型上可能存在 domain shift。因此，程式以 staged training、source weighting、finetune-only last epochs 與 transfer distillation 降低 domain shift，但仍需要在論文中明確揭露。

第三個風險是 proxy 指標的限制。compatibility score、Kd proxy、GC regularization、homopolymer penalty 與 G4 motif proxy 都是計算模型或規則 proxy，不能完全取代濕實驗測得的 Kd、kon/koff、血清穩定性、二級結構與非特異性吸附測試。

最後，程式設定中 generator config 包含 `pos_encoding="rope"`，且模型建立了 RoPE buffer；但目前 decoder layer 使用 PyTorch `MultiheadAttention` 時沒有實際將 RoPE rotation 套入 query/key。因此，若嚴格對齊現有程式，論文應描述為 causal Transformer decoder，而不應宣稱已完成 RoPE attention。若後續修正程式，才可更新該敘述。

## 測試與驗證策略

專案已有針對 scorer、generator 與整合流程的測試。scorer 相關測試涵蓋資料 schema validation、structure loading、loss 組合與 finetune data contract；generator 相關測試涵蓋 generator dataset/collator、conditional generator model、multi-token site encoder、length sweep、DPO preference building、soft-label DPO、KL regularization、specificity regularization 與 generator rerank loop。

論文實驗建議至少加入下列消融：

1. 移除 scorer reranking，只看 generator likelihood 排序。
2. 移除 site condition，測試 unconditional generator 的 compatibility drop。
3. 使用 pooled site embedding 取代 dense node embedding，測試 multi-token condition 的貢獻。
4. 移除 DPO，測試 preference refinement 對 scorer reward 與 diversity 的影響。
5. 對 target/off-target 同時計分，分析 specificity margin 分布。
6. 對 top candidates 做 docking、結構預測或外部實驗驗證，避免只依賴同一 scorer 閉環。

## 合理性說明

本系統的合理性在於將適體設計拆成判別與生成兩個互補問題。scorer 負責學習「什麼樣的 DNA 序列與蛋白質位點相容」，因此可利用 hard negatives、Kd、structure proxy 與 nucleotide supervision 強化生物物理判斷；generator 負責學習「在該位點條件下如何產生合法且多樣的 DNA 序列」，因此可利用 language modeling 與 conditional generation 建立可抽樣的序列分布。最後，scorer 再回到設計流程中篩選與偏好最佳化 generator 的候選。

這種設計比單獨訓練 generator 更合理，因為單純最大化序列似然只能產生像訓練資料的適體，不保證對指定 protein site 有選擇性；也比單獨使用 scorer 搜尋序列更可行，因為純 scorer 只能評分給定候選，無法有效探索巨大的 DNA 序列空間。scorer-generator 組合則同時具備候選探索能力與結合判別能力。

## 替代設計比較

專案中另有 site-conditioned discrete diffusion generator。diffusion 版本使用 mask corruption 與 denoising objective，模型約 6.46M 參數，48 diffusion steps，支援 time embedding、length conditioning、site cross-attention 與 classifier-free guidance。其正式 checkpoint `generator_diffusion_official_v1` validation loss 為 0.5904、token accuracy 約 0.7297、sequence validity 1.0、scorer compatibility mean 3.2440。

相較於自回歸 generator，diffusion generator 可在整段序列上並行建模，且 guidance 機制有助於加強條件控制；但 sampling 需要多步 denoising，推論成本較高，且目前主要 design pipeline 與 UI 使用的是 autoregressive `AptamerGenerator`。因此，本論文主模型建議描述為「dual-tower scorer/discriminator + autoregressive site-conditioned generator」，diffusion generator 則可作為後續替代架構或附錄比較。

## 程式碼對應

本章對應的主要程式與 artifacts 如下：

- `04_model_training/modeling/models/dual_tower.py`：scorer/discriminator 整合 protein tower、DNA tower 與多任務 heads。
- `04_model_training/modeling/models/protein_tower.py`：E(n)-equivariant protein site encoder，以及 generator 使用的 `encode_dense`。
- `04_model_training/modeling/models/dna_tower.py`：bidirectional Transformer DNA encoder 與 attention pooling。
- `04_model_training/modeling/models/heads.py`：compatibility、Kd、structure proxy 與 seq-map heads。
- `04_model_training/modeling/losses/loss_combiner.py`：scorer pretrain/finetune multi-task loss。
- `04_model_training/modeling/training/pretrain_runner.py` 與 `04_model_training/modeling/training/finetune_runner.py`：scorer staged training。
- `04_model_training/modeling/models/generator_model.py`：site-conditioned autoregressive generator。
- `04_model_training/modeling/training/generator_trainer.py`：LM pretraining、conditional finetuning 與 DPO。
- `06_inference/inference/predictor.py`：scorer inference API。
- `06_inference/inference/generator_inference.py` 與 `06_inference/inference/design_pipeline.py`：generator sampling、scorer reranking 與設計流程。
- `05_model_output/checkpoints/finetune_all_official_v6`：正式 scorer/discriminator checkpoint。
- `05_model_output/checkpoints/generator_lm_official_v3`、`05_model_output/checkpoints/generator_conditional_official_v3`、`05_model_output/checkpoints/generator_dpo_official_v4`：正式 generator staged checkpoints。
