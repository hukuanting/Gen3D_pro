# Conditional Generation XAI Report

## Core Question

條件式生成 XAI 要回答的核心問題不是「為什麼分數高」，而是：

> 蛋白質表面的哪些結構或化學性質，驅動 DNA 序列中每一個鹼基的選擇？

## Causal Chain Being Explained

```text
protein site graph
  -> frozen Protein Tower / site encoder
  -> site embedding
  -> generator cross-attention
  -> token-by-token DNA generation
  -> candidate sequence
```

## What This Analysis Does

- 讀取既有 generator cross-attention heatmaps。
- 建立每個 DNA 位置的解釋表。
- 依照生成鹼基 A/C/G/T 分組，分析不同鹼基是否注意不同 protein residues。
- 使用 attention entropy 找出 protein conditioning 較集中的 DNA 位置。
- 產生可放入口試或論文簡報的圖表。

## Summary

| Item | Value |
|---|---:|
| Generated sequences | 5 |
| Analyzed DNA positions | 150 |
| Protein residues | 19 |
| Mean attention entropy | 0.995 |
| Most focused position | 2 |
| Most focused base | T |
| Strongest base-type signal | G |

## Figures

![Base-type attention profiles](figures/base_type_attention_profiles.png)

**Interpretation:** 這張圖比較生成 A/C/G/T 時，平均最常被注意到的 protein residues。目前若四種鹼基的 top residues 高度重疊，代表 generator 較像讀取共享的 site-level context，而不是對每種鹼基形成非常明確不同的 residue rule。

![Per-base strongest residue conditioning](figures/per_base_top_attention.png)

**Interpretation:** 這張圖顯示每個 DNA 位置最強的 protein-residue conditioning。反覆出現的 residues 可作為後續 residue ablation 的優先測試對象。

![Attention entropy by position](figures/conditioning_entropy_by_position.png)

**Interpretation:** Entropy 越低代表該 DNA 位置越集中讀取少數 protein residues。目前若平均 entropy 接近 1，表示 attention 整體偏廣，因此需搭配介入實驗才能支持 causal claim。

## Biological Interpretation

如果某些鹼基，例如 G 或 T，穩定地注意特定帶正電、表面暴露或幾何上可接觸的 residues，表示 generator 的 G/T-rich behavior 可能部分由 protein surface conditioning 驅動。

如果不同鹼基的 attention profile 高度相似，則代表目前的 G/T-rich pattern 可能更多來自 DNA language-model prior 或資料分布偏差。

## Important Limitation

Cross-attention 是 information routing，不是 causal proof。更強的證據需要 residue ablation、conditioned vs null embedding generation、site embedding probing、DPO token log-ratio，以及 downstream docking / structural validation。
