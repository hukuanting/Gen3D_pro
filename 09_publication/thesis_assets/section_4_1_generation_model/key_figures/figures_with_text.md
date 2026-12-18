# 4.1 生成模型表現：最重要圖表

以下只保留多數機器學習與生成模型論文最常見的圖：loss、perplexity 與判別 accuracy。其他 diffusion、DPO 或完整總覽圖可放在備用資料，不建議全部塞進 4.1。

## 圖 4.1-1：Training / Validation Loss

![Training and validation loss](res_fig_4_1_key_loss_curve.png)

**可放入論文的解釋：**  
圖 4.1-1 顯示 protein-conditioned generator 在訓練過程中的 training loss 與 validation loss。兩條曲線皆隨 epoch 增加而下降，表示模型能逐步降低序列預測誤差；validation loss 在後期趨於平緩，代表模型已接近收斂。雖然 training loss 持續低於 validation loss，但兩者未出現快速發散，顯示模型未呈現嚴重 overfitting。

## 圖 4.1-2：Training / Validation Perplexity

![Training and validation perplexity](res_fig_4_1_key_perplexity_curve.png)

**可放入論文的解釋：**  
圖 4.1-2 以 perplexity 評估生成模型對 DNA/aptamer 序列分布的建模能力。Perplexity 越低代表模型對下一個 nucleotide token 的預測越穩定。結果顯示 training 與 validation perplexity 皆逐步下降，說明模型不只記憶訓練資料，也能在驗證資料上維持較好的序列生成機率估計。

## 圖 4.1-3：Scorer Pair Accuracy

![Scorer pair accuracy](res_fig_4_1_key_scorer_pair_accuracy.png)

**可放入論文的解釋：**  
圖 4.1-3 顯示 scorer 對 protein site--aptamer pair 的分類準確率。training accuracy 快速提升並接近穩定，validation accuracy 亦維持在較高區間，表示 scorer 能區分相容與不相容的蛋白質位點--aptamer 配對。此結果支持 scorer 作為 generator 條件表徵與偏好訊號來源的合理性。
