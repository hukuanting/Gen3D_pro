# Embedding Diagnostics Report

## Summary
- Samples analyzed: 717
- Targets represented: 224
- Best KD-locality embedding by Spearman: `dna_emb`

## Metrics
| Embedding | KNN Pearson | KNN Spearman | MAE log10(KD) | Target silhouette | PCA variance PC1+PC2 |
|---|---:|---:|---:|---:|---:|
| site_emb | 0.483 | 0.465 | 0.742 | 0.196 | 0.249 |
| dna_emb | 0.860 | 0.805 | 0.257 | 0.269 | 0.447 |
| joint_emb | 0.537 | 0.506 | 0.714 | 0.220 | 0.207 |

## Interpretation
The KNN test asks whether nearby points in each embedding space have similar experimental KD.
A stronger score means that the representation preserves affinity-relevant local structure.
This is a model-diagnostic test, not a wet-lab validation.

## Generated Figures
- `embedding_modality_pca_kd.png`
- `embedding_knn_kd_consistency.png`
- `embedding_signal_summary.png`