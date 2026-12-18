# Project Understanding Report

## Biological Interpretation

本專案處理的是 protein-aptamer interaction learning 與 structure-conditioned aptamer design。Aptamer 是否能 binding，不只取決於 DNA 序列本身，也取決於 protein binding surface 的幾何形狀、電荷分布、溶劑可及性、氫鍵潛力、芳香性、局部 pocket / curvature、以及 residues 是否形成可讓核酸穩定接近的表面。

Kd 是 binding affinity 的 quantitative label。低 Kd 通常代表較強結合，但文獻 Kd 會受 assay condition、target preparation、buffer、溫度、序列家族與資料來源影響。因此本專案合理的目標不是把 Kd 當成無誤差真值，而是學習能反映 binding strength 的可排序 signal。

## Problem Reformulation

原始生物問題：

> 給定一個 protein 或 protein binding site，設計或評估可能結合的 DNA aptamer。

工程上被拆成四個問題：

1. **Representation learning**  
   學習 protein site graph embedding、DNA embedding、joint embedding。

2. **Compatibility prediction**  
   預測 protein-site / aptamer pair 是否相容。

3. **Kd proxy regression / ranking**  
   學習 experimental Kd 的 monotonic / affinity-related signal。

4. **Conditional generation**  
   使用 protein site embedding 條件化 DNA generator，產生 candidate aptamers，再由 scorer 排序。

## Data Flow

資料流如下：

```text
Literature aptamer data / AF3-derived complexes / RCSB protein-DNA complexes
-> master metadata
-> complex-to-pure protein site mapping
-> per-site contact residue extraction
-> protein site graph construction
-> DNA sequence and Kd supervision
-> scorer pretraining / finetuning
-> generator LM pretrain / conditional finetune / DPO
-> all-site inference and ranking
-> XAI evidence package
```

重要輸入：

- Protein site graph：
  - `x_lock`: 33-dim interpretable residue features。
  - `x_esm`: 64-dim protein sequence-context embedding。
  - `pos`: 3D residue coordinates。
  - `edge_index`, `edge_attr`: graph geometry and local relationships。
  - `node_contact_mask`: contact-residue supervision where available。

- DNA / aptamer：
  - DNA tokens。
  - sequence length。
  - folding-related features。
  - optional DNA contact / base supervision。

重要輸出：

- Compatibility score。
- Kd proxy。
- Site-wise scores。
- All-site score。
- Generated aptamer candidates。
- XAI figures and reports。

## Architecture Proposal

目前架構是合理的 hybrid design：

1. **Protein tower**
   - 將 protein binding patch 視為 graph。
   - 同時使用 interpretable LOCK features、ESM embeddings、3D geometry。

2. **DNA tower**
   - 將 DNA sequence 與 folding-related features 編碼成 aptamer representation。

3. **Dual-tower scorer**
   - 輸出 compatibility 與 Kd-related signal。
   - 適合 many-candidate ranking。

4. **Conditional generator**
   - Autoregressive DNA generation。
   - Cross-attention 接收 protein site context。
   - Generator 產生序列，scorer 作為 structure-aware filter。

5. **All-site inference**
   - 對多個 protein sites 同時評估。
   - 使用 `all_site_score = 0.7 * min_compatibility_score + 0.3 * mean_compatibility_score`。
   - 避免只對單一 site 好、其他 site 差的 candidate 排名過高。

## Model Input / Output Meaning

### Scorer input

- Protein site graph。
- Aptamer sequence。
- DNA folding-related features。

### Scorer output

- Compatibility logit / score：protein-site 與 DNA 是否相容。
- Kd proxy：binding strength 的模型內部連續訊號。

### Generator input

- Protein site embedding。
- Optional length conditioning。

### Generator output

- DNA sequence tokens。
- Cross-attention weights 可用於分析 generator 是否使用 protein-site context。

## Research Purpose

### Kd prediction

Kd prediction 的目的不是取代實驗，而是檢查模型是否學到 binding strength 的方向性。若 prediction 與 log10(Kd) 有穩定 Spearman correlation，代表模型能保留 affinity rank information。

### Interaction learning

Interaction learning 的目的，是證明模型不只是記住 G-rich aptamer 或 target name，而是真的把 protein surface context 與 DNA sequence pattern 配對起來。因此 XAI 必須同時看：

- Protein-site features。
- DNA sequence properties。
- Joint embedding。
- Attention。
- Perturbation / controls。
- Reliability / uncertainty。

## Current XAI Understanding

目前已有 XAI 證據：

- SHAP 顯示 surface exposure、charge、B-factor、arginine、density 是 scorer 重要特徵。
- Kd validation 顯示 `kd_pred_raw` vs `log10(Kd)` Pearson = 0.551、Spearman = 0.563。
- Embedding diagnostics 顯示 intermediate representations 保留 affinity neighborhood structure。
- Attention analysis 顯示 generator 有 protein-site conditioning，但 contact residue enrichment 不顯著。
- Rule-based validation 顯示 model output 與 SASA、charge、aromaticity、B-factor 等 interpretable properties 有關。
- E2E golden controls 揭露模型能區分部分 positive / motif-destroyed cases，但 shuffled / GC-rich controls 仍有 false-positive risk。

本次新增的 advanced XAI pipeline 將這些證據整合成可重跑的 paper-ready package。

## Risk and Bias Analysis

1. **Assay heterogeneity**  
   Kd 來自不同文獻與條件，不應過度解讀絕對值。

2. **AF3-derived structure artifacts**  
   結構可能有 hallucination 或 confidence issue，需要 structure confidence 與 downstream validation。

3. **Sequence-family leakage**  
   DNA embedding 的高 Kd locality 可能混入 sequence similarity / target family bias。

4. **G-rich shortcut risk**  
   Thrombin aptamers 的 G-rich/G4 biology 合理，但模型若對所有 target 都偏好 G-rich，會造成 shortcut。

5. **Attention overclaim risk**  
   Attention 不能直接等同 contact causality。

6. **All-site scoring limitation**  
   All-site compatibility 不等於同時 3D binding；仍需要 docking、folding、MD 或 wet-lab validation。

## Testing Strategy

建議測試層次：

1. **Unit tests**
   - sequence feature extraction。
   - vector parsing。
   - figure/report generation。
   - attribution tensor shape。

2. **Synthetic biological sanity tests**
   - charged exposed patch vs buried neutral patch。
   - motif-preserved vs motif-destroyed aptamer。
   - shuffled DNA with same composition。

3. **Model behavior tests**
   - known positive recovery。
   - hard-negative discrimination。
   - target-swap control。
   - held-out target-family split。

4. **XAI stability tests**
   - SHAP vs saliency vs integrated gradients agreement。
   - perturbation / occlusion consistency。
   - embedding KNN consistency under split-aware controls。

## Why This Is Logically Sound

模型可信度不能由單一圖證明。合理的證據鏈應同時涵蓋：

1. Input features 是否有生物意義。
2. Intermediate embeddings 是否保留 affinity structure。
3. Output 是否與 Kd 有 non-random relationship。
4. Attribution 是否指向 binding-relevant protein-site properties。
5. Generator 是否使用 protein-site context。
6. Controls 是否揭露成功與失敗模式。
7. Uncertainty 是否能標出不可靠區域。

這樣才能把「black-box prediction」轉成「可檢查、可被反駁、可逐步改進」的 scientific model。

## Alternative Design Comparison

- Sequence-only model：容易訓練，但無法解釋 protein surface compatibility。
- Docking-only pipeline：物理可解釋，但速度慢且對初始結構敏感。
- Retrieval-only aptamer search：穩定但不是 de novo design。
- End-to-end structure generator：理想但需要更多 supervision 與更強驗證。
- Current hybrid scorer + generator：在可行性、可解釋性、生成能力之間取得平衡。
