# Thrombin 歷史實驗證據核對

**結論**　論文六條 SPR 候選全數出現在 Git 舊版的兩份生成清單和各自的前 25 筆中。兩份摘要記錄的版本都是 DPO V3。目前工作區的另外四份輸出均未命中。這項比對補上了候選來源紀錄，仍不能確認指定 exosite 專一性、證明版本間的優劣，或將過去的實測結果歸給 V4。

這是既有證據的回溯分析。沒有新訓練、折疊、序列設計或新增實驗量測。來源為本機 [碩士論文](../09_publication/exports/碩士論文_2.pdf) 與下列專案檔案。頁數採 PDF 閱讀器自第 1 頁起算。

## 哪些證據可以對上

| 主張 | 核對方式 | 結果 |
|---|---|---|
| 論文與展示案例是同一批候選 | PDF 第 67–68 頁表 3、結構表、UI 內的六個對應 ID | 6/6 全長一致 |
| 展示中的兩種數值有原文依據 | PDF 第 82 頁表 6 對 UI 資料 | 6/6 成對一致。兩種擬合來自同一批候選 |
| 兩組擬合對候選的排序一致 | 對六條候選的所有無序配對比較次序 | 15 對中 4 對反轉，0 對平手。這 15 對不是獨立實驗 |
| Git 舊版兩份生成清單能否對回論文 | 去除前後空白、統一大小寫、全長精確比對 | 834 條不同序列中，命中 6/6 |
| 現工作區四份輸出能否對回論文 | 同一精確比對規則 | 可辨識的 1,352 條不同序列中，命中 0/6 |
| Thrombin 與 HSA 訊號有差異 | 人工逐圖核對 PDF 第 87 頁圖 47 | 5 與 10 nM 各有 6/6 個面板的 thrombin 柱較高，1 nM 為 5/6 |
| 訊號可歸屬到指定 exosite | PDF 第 88–91 頁的解讀和作者列出的限制 | 未獲獨立確認。E1、E2 表示設計歸組，不能當作已量測的位點標籤 |

五濃度擬合值除以三濃度擬合值，逐候選比值的中位數為 11.795，範圍 1.0219–15.5405。這是對擬合選擇的敏感性，無法判定哪個擬合較接近真值。HSA 圖僅核對方向，未取得逐筆原始訊號，不據此估計選擇性倍數。不同濃度也不是獨立批次。

## Git 歷史追溯

固定版本為 2026-04-30 的 `fcd3f8ae5616774c2be87bfaacffd40dfd2e18cd`。核對程式直接讀取本機 Git 物件，不切換分支、不還原整個工作區。兩個批次均位於舊版的 `sandbox/new_model/artifacts/inference/`。

| 批次 | 完整清單 | 前 25 筆 | 論文表 3 與表 6 對應 |
|---|---:|---:|---|
| official_v3_hd1_final | 398 列，命中 3 條 | 命中 3 條 | E1-1、E1-2、E1-3 |
| official_v3_hd22_final | 436 列，命中 3 條 | 命中 3 條 | E2-1、E2-2、E2-3 |

每份前 25 筆與完整清單開頭順序一致，兩組各自的批次摘要、跨位點摘要及清單首筆一致。兩份批次摘要均引用 `generator_dpo_official_v3/best.pt`，沒有權重雜湊。八個歷史檔案的 SHA-256 已記錄在 JSON 的 `historical_git_identity` 中。

先前清理時已刪除本機 V3 權重。當時以後續版本是否依賴它作為清理依據，漏查了本次找到的論文來源。檢查本機六個可達 Git 版本與現存模型目錄後，未找到可驗證的該版權重副本。歷史清單能證明候選曾列入歸檔，不能證明唯一生成來源、重建當時的權重內容或確認分子實際結合位置。六條是經挑選的候選，不能用它們推算全部 834 條的結合成功率。

## 目前工作區輸出範圍

相對於本機 06_inference/outputs，未重複計入兩份已確認為子集合的 top 清單。

| 檔案 | 總列 | 可精確核對的不同序列 | 表 3 命中 |
|---|---:|---:|---:|
| thesis_len1_40_workflow/design/ALL_SITES/ranked_candidates_all_sites.csv | 750 | 750 | 0 |
| ui_design/ALL_SITES/ranked_candidates_all_sites.csv | 469 | 469 | 0 |
| ui_inference/designed_aptamers_thrombin.csv | 131 | 130 | 0 |
| final_screening_results/FINAL_DRUG_CANDIDATES_REPORT.csv | 3 | 3 | 0 |

一列有未定鹼基，單獨列為不可精確比對。前兩份輸出的摘要均記錄 generator_only 和 unscored，未記錄 generator_ckpt_sha256。不能從路徑名稱反推出當時使用的權重內容。未命中僅限上述檔案，不能推出其他歷史執行從未產生這些序列。

## 重現

從專案根目錄執行。本次 PDF 核對使用原有 aptagen3d 環境的 Python 3.10.19 和 PyMuPDF 1.27.2.2，Git 需已有上述提交的本機物件。缺少歷史物件會停止核對，不會記成零命中。專案 .venv 可執行不依賴 PDF 的單元測試。七項測試只驗證核對程式，不計為生成模型實驗。

~~~powershell
python -m scripts.validation.audit_thrombin_evidence
.\.venv\Scripts\python.exe -m unittest scripts.validation.test_thrombin_evidence -v
~~~

[結果與來源雜湊](thrombin-evidence.json) · [核對程式](../07_validation/validation/audit_thrombin_evidence.py) · [測試](../07_validation/validation/test_thrombin_evidence.py) · [展示資料](../08_application/ui/science.py) · [結構表](../09_publication/paper/analysis/structure_prediction_metrics_top_models.csv)

圖 47 與限制段落為人工判讀，程式以 PDF 和圖檔雜湊檢查是否仍為審閱版本。其他欄位由程式重算。沒有將候選序列寫入報告。
