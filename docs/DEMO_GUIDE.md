# AptaGen-3D 展示流程

## 啟動

請在專案根目錄執行以下命令。

```powershell
python -m pip install -r requirements-demo.txt
streamlit run 08_application/app.py --server.port 8501
```

開啟 `http://127.0.0.1:8501/?demo=1`。也可以執行 Windows 的 `08_application/run_ui.bat`，再在首頁按「載入 Thrombin / HD22 展示案例」。

## 五分鐘導覽

1. 在首頁載入展示案例。系統會載入 `06_inference/inference_data/thrombin.cif`、`06_inference/inference_data/hd22_ans.cif`，以及 `09_publication/paper/analysis/structure_prediction_metrics_top_models.csv`。
2. 在「目標與位點」查看蛋白質鏈、核酸鏈與 4.5 Å 幾何接觸。紅色標記是介面候選殘基，不代表已完成實驗驗證。
3. 在「設計空間」檢視長度、GC、同聚物與候選池規則。這些是 developability gate，不是 binding label。
4. 在 reference comparison 選擇 E1/E2 候選，對照 apparent Kd、ipTM、mean pLDDT、接觸對與 buried SASA。
5. 在「PK / ADMET」啟動 paired baseline/modified simulation。輸出會寫入 ignored 的 `06_inference/outputs/ui_admet/`，只有兩邊都成功才顯示 fold-change。
6. 在「結合穩定性」選候選執行較重的結構分析。這需要本機工具與時間，展示模式可先跳過。

## 講解時要明確說明

- `apparent Kd` 是目前資料契約中的 primary SPR summary；five-concentration Kd 保留為 diagnostic value。
- ipTM、pLDDT、介面面積與 XAI attribution 是結構或模型 proxy。
- PBPK/ADMET 是 in-silico prioritization，不能取代實驗或毒理評估。
- 沒有 checkpoint 的雲端展示仍可瀏覽 reference evidence；真正的 live generation 需要 `05_model_output/checkpoints/` 與對應的 `01_raw_data/` and `03_training_data/`。

## 雲端展示

在 Streamlit Community Cloud 建立 App 時：

1. Repository 選 `hukuanting/Apta3D`。
2. Branch 選本次發布的 branch。
3. Main file 選 `08_application/app.py`。
4. Advanced settings 的 dependency file 選 `requirements-demo.txt`。
5. 分享網址時附上 `?demo=1`，例如 `https://<app>.streamlit.app/?demo=1`。

如果平台只接受預設 `requirements.txt`，仍可啟動，但會安裝完整研究環境，部署時間和記憶體需求會明顯增加。
