# XAI Analysis Plan

## Objective

本專案 XAI 的核心目標是證明模型不是 black-box，而是學到 protein-aptamer interaction 與 Kd-related biological patterns。

最新重點已重新定義：

```text
條件式生成 XAI 要回答的不是「分數為何高」，
而是「蛋白質表面的哪些結構/化學性質，
驅動 DNA 序列中每個鹼基的選擇」。
```

因此 XAI 分成兩條主線：

1. **Generator XAI**
   - 解釋 protein site 如何逐位驅動 DNA token generation。
   - 這是現在最重要的主軸。

2. **Scorer / Kd XAI**
   - 解釋 compatibility score、Kd-related output、ranking behavior。
   - 這仍然重要，但不能取代 generator token-level explanation。

---

## A. Generator XAI Plan

### A1. Cross-Attention by DNA Position and Base Type

- Status: implemented in `XAI/conditional_generation_xai.py`
- What: 讀取 generator cross-attention heatmaps，建立每個 DNA 位置的 top attended residues，並依 A/C/G/T 分組。
- Why important: 這是條件式生成最直接的 information-routing evidence。
- Biological interpretation: 若 G/T/A/C 對應不同 protein residue profiles，表示蛋白質表面訊號可能影響鹼基選擇。
- AI interpretation: cross-attention 顯示 generator 在產生 token 時讀取哪些 protein context。
- Hypothesis: 產生 G 或 T 時，模型可能更注意特定 charged / exposed / geometry-related residues。
- Expected insight: 區分 G/T-rich bias 是 protein-conditioned signal，還是 DNA prior。
- Output: `XAI/outputs/conditional_generation_xai/`

### A2. Attention Aggregation / Rollout Correction

- Status: partially implemented as layer/head/base aggregation; full rollout depends on available layer-wise tensors.
- What: 跨 attention head、layer、DNA position 統合 cross-attention。
- Why important: 單層 attention 可能只反映局部資訊流。
- Biological interpretation: 更穩定地找出與特定鹼基生成相關的 protein region。
- AI interpretation: cross-attention 是 `[DNA position] x [protein residues]`，不能直接套用 self-attention 方陣 rollout。
- Hypothesis: 經跨層統合後，真正重要的 residues 會更穩定出現。
- Expected insight: 取得更可靠的 per-token protein conditioning map。

### A3. Generator Residue Ablation

- Status: next priority.
- What: 固定 sequence prefix 與 target DNA position，逐一遮蔽 protein residues，觀察原本 token 的 probability / logit 是否下降。
- Why important: 這是從 attention observation 走向 causal intervention 的關鍵。
- Biological interpretation: 若遮蔽某殘基使特定鹼基機率下降，該殘基可視為該鹼基生成的 model-causal residue。
- AI interpretation: intervention-based token attribution。
- Hypothesis: attention peak residues 若真的重要，遮蔽後 token probability 應下降。
- Expected insight: 建立「殘基 -> DNA 位置 -> 鹼基」的因果式解釋表。

### A4. Conditioned vs Null Embedding Generation

- Status: next priority.
- What: 使用真實 site embedding 與 zero/null embedding 分別生成序列，比較 token difference。
- Why important: 分離 protein conditioning 與 DNA language-model prior。
- Biological interpretation: 若某些鹼基只有在有 protein site 時出現，表示它們可能由蛋白質條件驅動。
- AI interpretation: counterfactual conditioning test。
- Hypothesis: protein conditioning 應改變部分 token，而非完全複製 unconditional prior。
- Expected insight: 估計候選序列有多少特徵來自 protein site。

### A5. Site Embedding Probing

- Status: next priority.
- What: 用 linear probe / Ridge regression 從 site embedding 預測 charge、SASA、curvature、hydrophobicity、aromaticity。
- Why important: Generator 只能透過 site embedding 接收蛋白質資訊，因此必須確認 embedding 保留哪些生物物理性質。
- Biological interpretation: 若 embedding 可預測 charge，表示 generator 有機會利用 electrostatic information。
- AI interpretation: representation probing。
- Hypothesis: site embedding 應保留 surface exposure、charge、geometry 等 binding-relevant properties。
- Expected insight: 說明 generator 的 protein condition 主要包含哪些 biological semantics。

### A6. DPO Before/After Generation Analysis

- Status: planned.
- What: 對相同 site embedding，比較 DPO 前 reference generator 與 DPO 後 policy generator 的生成分布。
- Why important: DPO 可能強化有用 motif，也可能放大 dataset bias。
- Biological interpretation: 檢查 DPO 是否強化 G-rich / aptamer-like pattern。
- AI interpretation: distribution shift and preference optimization analysis。
- Hypothesis: DPO 應提升 scorer-preferred features，但不應只增加 trivial G/T-rich bias。
- Expected insight: 了解 preference training 對 token-level generation 的影響。

### A7. Token-Level DPO Log-Ratio

- Status: planned.
- What: 計算每個 token 的 `log p_policy - log p_reference`。
- Why important: 定位 DPO 在序列哪些位置施加偏好壓力。
- Biological interpretation: 若 DPO 強化特定 motif 位置，可與 known aptamer motif 或 predicted hotspot 對照。
- AI interpretation: token-level preference attribution。
- Hypothesis: DPO 壓力應集中在 functional motif 或 protein-conditioned positions。
- Expected insight: 分辨 DPO 是強化 biological signal 還是 sequence shortcut。

---

## B. Scorer / Kd XAI Plan

### B1. Feature Attribution

- Status: implemented.
- What: 使用 attribution 分析 `x_lock` protein-site features 對 compatibility / Kd-related output 的影響。
- Why important: 檢查 scorer 是否使用具生物意義的表面特徵。
- Biological interpretation: Surface exposure、charge、Arginine、B-factor、density 與 nucleic-acid binding surface 有關。
- AI interpretation: feature-level explanation。
- Hypothesis: binding-relevant surface chemistry should dominate attribution。
- Expected insight: scorer 不是只學到無意義 pattern。
- Output: `feature_attribution_grouped.png`

### B2. Kd Prediction Behavior

- Status: implemented.
- What: 比較 model Kd-related output 與 experimental log10(Kd)。
- Why important: 驗證模型是否具有 affinity-ranking signal。
- Biological interpretation: Kd 越低通常代表 affinity 越強；模型若能維持 rank correlation，表示學到 binding strength pattern。
- AI interpretation: regression / ranking validation。
- Hypothesis: model output should correlate with log10(Kd) better than random。
- Expected insight: 支持模型有 Kd-related biological pattern。
- Current result: Pearson 0.551, Spearman 0.563。

### B3. Embedding / Latent Space Analysis

- Status: implemented.
- What: 分析 site_emb、dna_emb、joint_emb 的 KNN affinity consistency 與 latent clustering。
- Why important: interaction signal 應存在於 representation geometry 中。
- Biological interpretation: 相近 embedding 若有相近 affinity，表示 latent space 有生物語意。
- AI interpretation: representation diagnostics。
- Hypothesis: joint embedding should best preserve affinity neighborhoods。
- Current result: joint_emb KNN Spearman 0.480。

### B4. Biological Property Correlation

- Status: implemented.
- What: 將 protein-site properties 與 model output / experimental Kd 做 correlation。
- Why important: 把模型行為連回人類可理解的 biophysics。
- Biological interpretation: SASA、charge、B-factor、aromaticity 可能影響 binding。
- AI interpretation: global behavior check, not causality。
- Hypothesis: model output should vary with binding-relevant surface properties。

### B5. Residue-Level XAI

- Status: implemented for scorer.
- What: Integrated Gradients、saliency、occlusion、counterfactual residue scan。
- Why important: 找出 model-predicted hotspot residues。
- Biological interpretation: 這些 residues 可用於 docking inspection 或 mutation hypotheses。
- AI interpretation: local explanation and intervention-style validation。
- Hypothesis: important residues should have high attribution and large occlusion drop。
- Output: `XAI/outputs/residue_level_xai_smoke/`

### B6. All-Site XAI Annotation

- Status: implemented.
- What: 將 top residues、top features、occlusion drop、counterfactual gain 加到 ranked candidate CSV。
- Why important: 讓 all_site_score 從單一分數變成可解釋報告。
- Biological interpretation: 可知道每個 site 的 limiting residues / key features。
- AI interpretation: candidate-level explanation augmentation。
- Hypothesis: top-ranked candidate should have interpretable support across sites。

---

## C. Analyses Not Suitable To Overclaim Now

1. **Attention as contact map**
   - 目前 contact enrichment 不顯著。
   - Attention 可說明 information routing，但不能直接說是真實接觸。

2. **GNNExplainer as primary method**
   - Protein Tower 是 custom EGNN，不適合直接用 PyG GNNExplainer 當主證據。
   - 目前以 IG / occlusion / counterfactual 為主。

3. **Counterfactual residue swap as real mutation free energy**
   - 它只改 input feature，沒有重建 3D 結構。
   - 適合產生 hypothesis，不適合當 wet-lab conclusion。

4. **Absolute Kd prediction**
   - Kd label 受 assay heterogeneity 影響。
   - 目前主張 affinity-informative ranking，不主張取代實驗 Kd。

---

## D. Reproducible Commands

Advanced artifact-based XAI:

```bash
python XAI/advanced_xai_analysis.py
```

Conditional generation XAI:

```bash
python XAI/conditional_generation_xai.py
```

Gradient attribution smoke test:

```bash
python XAI/gradient_attribution.py \
  --checkpoint checkpoints/finetune_all_official_v6/best.pt \
  --dataset-path data/finetune/finetune_feature_dataset_per_site \
  --output-dir XAI/outputs/gradient_attribution_smoke \
  --n-background 5 \
  --n-test 8 \
  --ig-steps 8 \
  --expected-gradient-draws 4 \
  --device cpu
```

Residue-level XAI smoke test:

```bash
python XAI/residue_level_xai.py \
  --checkpoint checkpoints/finetune_all_official_v6/best.pt \
  --dataset-path data/finetune/finetune_feature_dataset_per_site \
  --sample-index 0 \
  --output-dir XAI/outputs/residue_level_xai_smoke \
  --ig-steps 4 \
  --top-residues 3 \
  --device cpu
```

All-site candidate annotation:

```bash
python XAI/all_site_xai_annotator.py \
  --checkpoint checkpoints/finetune_all_official_v6/best.pt \
  --design-dir results/ui_design/ALL_SITES \
  --ranked-csv results/ui_design/ALL_SITES/ranked_candidates_all_sites.csv \
  --output-dir XAI/outputs/all_site_xai_annotations \
  --top-n 3 \
  --ig-steps 32 \
  --device cpu
```
