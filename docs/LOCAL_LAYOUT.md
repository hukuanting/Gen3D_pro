# AptaGen-3D 實體目錄

研究目標為輸入蛋白質結構，由使用者指定結合位置，生成候選適體。

專案不使用 Junction。所有路徑以 repository 根目錄為基準。搬機時請另外備份 Git 忽略的研究資料、模型、結果、匯出檔與封存資料。

| 目錄 | 內容 |
|---|---|
| 01_raw_data | rcsb、finetune 原始資料及既有中間表 |
| 02_data_processing | preprocessing、data_prep、feature_extraction、utils |
| 03_training_data | pretrain、finetune 資料 |
| 04_model_training | core、modeling、training |
| 05_model_output/checkpoints | 權重與歷史訓練紀錄 |
| 06_inference | inference 程式、inference_data 測試資料、outputs 本機結果 |
| 07_validation | validation、docking、xai 程式、xai_reports 報告、admet |
| 08_application | app.py、ui、run_ui.bat、temp_ui_uploads |
| 09_publication | paper、thesis、thesis_assets、figures、exports |
| experiments/sandbox | 歷史實驗 |
| third_party | APBS、fpocket |
| archive | 歷史暫存資料 |

## Python 路徑

根目錄 scripts.py 定義 scripts 套件的搜尋目錄。04_model_training/modeling/__init__.py 另外註冊 06_inference，保留既有 scripts.modeling.inference 匯入名稱。這兩個檔案都需要保留。從根目錄執行 python -m pytest。Windows 啟動器預設使用目前環境的 python，可透過 PYTHON_EXE 覆寫。

歷史報告、模型內嵌設定和資料表保留當時紀錄的路徑，不能假設舊環境仍存在。請勿執行舊版 local-layout.ps1。
