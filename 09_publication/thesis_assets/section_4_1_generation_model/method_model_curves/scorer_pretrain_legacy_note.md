# Scorer Pretrain Legacy Figure

這張圖是由舊版 `Discriminator pretrain` 截圖近似重建，用來補上方法學中 scorer pretraining 的 loss curve。論文第三章以 `Scorer--Generator` 作為主架構名稱，因此圖題與正文建議統一使用 `Scorer`；`discriminator` 僅作為功能描述或首次出現時的括號說明。因為目前工作區沒有找到對應的原始 `history.csv`、`history.json` 或 checkpoint，正文或圖說建議標註為舊訓練紀錄重建圖，不建議用它回報精確最佳 epoch 或精確最小 validation loss。

- PNG: `thesis_assets/section_4_1_generation_model/method_model_curves/res_00_scorer_pretrain_legacy_loss_curve.png`
- PDF: `thesis_assets/section_4_1_generation_model/method_model_curves/res_00_scorer_pretrain_legacy_loss_curve.pdf`
- Reconstructed data: `thesis_assets/section_4_1_generation_model/method_model_curves/scorer_pretrain_legacy_reconstructed.csv`

建議放在 4.1 的文字：

scorer pretraining 的 loss curve 顯示模型在前數個 epoch 快速降低訓練與驗證損失，之後 validation loss 約在 0.6 附近進入平台期。此趨勢表示 pretraining 階段已學到 protein site--aptamer pair 的基本相容性判別訊號，可作為後續 finetuning 與 generator 條件訊號的初始化基礎。然而，由於目前僅保存舊版圖檔而非完整訓練 history，此圖主要用於呈現訓練收斂趨勢，不用於精確比較最佳 epoch。

LaTeX 片段：

```tex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.72\linewidth]{\detokenize{thesis_assets/section_4_1_generation_model/method_model_curves/res_00_scorer_pretrain_legacy_loss_curve.png}}
  \caption{Scorer pretraining loss reconstructed from the legacy training record.}
  \label{fig:scorer-pretrain-legacy-loss}
\end{figure}
```
