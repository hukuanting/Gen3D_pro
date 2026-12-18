# 從 DNA aptamer 擴展到 RNA 與蛋白質互作

**可共用的是來源、分子分類與證據紀錄。現有資料尚不能證明生成能力能跨分子類別轉移。** 本機有 DNA 與 RNA aptamer 的互作表，還有含多種分子的結構索引。純蛋白質互作和 nanobody 的數字來自外部論文摘要，未匯入個別樣本。

本輪獨立使用原始文獻表與結構索引。沒有讀取歷史模型權重或生成清單，沒有折疊、生成分子或重新執行過往實驗。

## 哪些欄位可以共用

一筆資料可以同時屬於多個分類維度。舉例來說，一個 RNA aptamer 與蛋白質互作時，材料是 RNA，分子類別是核酸適體，互作對象是蛋白質。nanobody 屬於單域抗體，在抗原為蛋白質時可同時屬於蛋白質互作。一般 PPI 紀錄並不因此具備 nanobody 身分。分類用語參照 [NLM 核酸適體](https://meshb.nlm.nih.gov/record/ui?ui=D052157) 和 [NLM 單域抗體](https://meshb.nlm.nih.gov/record/ui?ui=D061905)。

| 維度 | 本輪欄位 | 解讀 |
|---|---|---|
| 來源與範圍 | source、location、snapshot | 分辨本機檔案與文獻統計。沒有版本日期時保留檔案雜湊 |
| 統計單位 | unit、count | 文獻列、分子紀錄、互作紀錄、結構索引列、複合體結構各自計數 |
| 材料與修飾 | material、variant | DNA、RNA、蛋白質、XNA 與未判定。修飾狀態只依來源欄位 |
| 分子類別與對象 | role、partner | 核酸適體、nanobody、其他互作參與者及其對象分開記錄 |
| 證據 | evidence | 分子註釋、同一結構內共現、來源報告的互作、外部統計分列 |

聚合物型別參考 [wwPDB 的 polymer type 定義](https://mmcif.wwpdb.org/dictionaries/mmcif_pdbx_v50.dic/Items/_entity_poly.type.html)。互作紀錄的計數參考 [HUPO PSI-MI](https://www.psidev.info/molecular-interactions) 和 [IntAct 對證據與實驗的區別](https://www.ebi.ac.uk/intact/about)。此研究目錄是本機摘要格式，沒有宣稱通過這些標準的完整驗證。

## 本機有多少資料

| 來源 | 可核對的計數 | 限制 |
|---|---|---|
| UTexas，1,495 列 | DNA 909，RNA 583，XNA 3 | DNA 包括 896 筆 ssDNA、1 筆 dsDNA 和 12 筆修飾類。RNA 包括 438 筆 ssRNA 和 145 筆修飾類 |
| AptaDB 分子表，1,293 筆 | DNA 1,029，RNA 264 | 1,256 個分子 ID 有對應互作，37 個沒有對應列。缺列不能推為不結合 |
| AptaDB 互作表，1,350 列 | 對象標為蛋白質的有 639 列，其中 DNA 475、RNA 164 | 其餘 711 列為其他對象。互作次數與分子數不可相加 |
| 本機結構索引，9,390 列 | 全部含 DNA，1,338 列另有 RNA，3,161 列的蛋白質計數至少為二 | 這些類別重疊。索引記錄了分子計數，未核對分子之間的直接互作 |

9,390 個索引 ID 均有同名 CIF，另有 4 個檔案未對上索引。只有 1 個標題命中 nanobody、VHH 或單域抗體相關詞，未據此認定分子身分。此處只核對索引與檔名，未分析座標。

## 外部資料的範圍

[NAStructuralDB 論文表 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12973472/) 的 2025 年 10 月快照報告下列規模。這是論文的全量統計，與本機列數分開保存。

| 類別 | 複合體結構數 | 來源 PDB 條目數 |
|---|---:|---:|
| 蛋白質異源二聚體 | 76,599 | 23,954 |
| Nanobody 與抗原複合體 | 2,768 | 1,469 |

一個 PDB 條目可含多個複合體。兩種計數都不能當成獨立親和力量測數。沒有下載外部序列或結構，也沒有把文獻數量列入本機資料量。

## 五輪新對照

**研究問題**　如果完全不看分子內容，光靠出版資訊能否預測資料庫的 Kd 欄位是否填有可解析的正數？

UTexas 共 1,495 列，排除 4 列無法解析來源識別碼的紀錄，以及 4 列未納入人類 thrombin 測試群的相關紀錄。剩餘 1,487 列按 PubMed ID 與 DOI 關聯分組。每篇文獻權重相同，三組沒有共用文獻。這是單次固定切分，不做交叉驗證。

| 集合 | 文獻群組 | 列 | 有可用數值 | 逐列比例 | 每篇等權比例 |
|---|---:|---:|---:|---:|---:|
| 訓練 | 376 | 1,085 | 781 | 71.98% | 79.77% |
| 驗證 | 116 | 372 | 300 | 80.65% | 82.46% |
| 人類 thrombin 保留測試 | 7 | 30 | 24 | 80.00% | 76.19% |
| 其中 ssDNA 子集 | 3 | 17 | 12 | 70.59% | 61.11% |

同文獻內有 42 組序號重複，其中 3 組的數值收錄狀態不一致。本分析保留這些列，避免武斷合併。ssDNA 是測試集子集，沒有當作另一批獨立資料。

| 對照模型 | 驗證 Brier | 測試 Brier | 測試 log loss |
|---|---:|---:|---:|
| R1 固定比例 | **0.1454** | **0.1827** | **0.5527** |
| R2 年份 | 0.1468 | 0.1854 | 0.5561 |
| R3 期刊 | 0.1500 | 0.2176 | 0.6629 |
| R4 每篇收錄量 | 0.1473 | 0.1922 | 0.5772 |
| R5 三者合併 | 0.1515 | 0.2210 | 0.6501 |

以驗證 Brier 最小者選定 R1，測試時未重新選模。Brier 是預測機率與實際有無紀錄的均方差，愈低愈好。R1 只需保存訓練集文獻平均值約 0.7977，本身沒有分子辨識能力。它與自己比較的差值必然是零，因此另列 R2–R5 對 R1 的事後探索性比較。結果不能解讀為資料完全沒有偏差。

![文獻等權誤差與跨材料比較](../07_validation/reporting_bias/reporting_bias.png)

## 跨 DNA 與 RNA 的探索結果

僅比較明確標為 ssDNA、ssRNA 的紀錄。沿用開發區切分並排除 1 篇同時有兩種材料的訓練文獻。來源模型使用 218 篇 ssDNA 或 116 篇 ssRNA 文獻訓練。對兩個模型都使用完全相同的目的材料驗證文章。此處沒有使用 thrombin 保留測試群。

| 方向 | 驗證文獻 | 跨材料 R5 | 同材料 R5 | 差值及文獻重抽樣 95% 區間 |
|---|---:|---:|---:|---:|
| ssDNA → ssRNA | 33 | 0.1401 | 0.1127 | +0.0274 [ +0.0016, +0.0518 ] |
| ssRNA → ssDNA | 70 | 0.1688 | 0.1646 | +0.0043 [ −0.0106, +0.0210 ] |

在這份文獻表中，直接沿用 ssDNA 的出版資訊模型來預測 ssRNA 記錄完整度，誤差較大。反向區間跨零，資料不足以確定差異方向。兩組的文章構成與訓練數量不同，不能將差異歸因為 DNA 或 RNA 的生物特性。區間只反映固定模型下測試文獻組成的變化。

## 結論邊界

同一批「有 Kd 數值」的紀錄，即使將所有未觀測位點的歸屬互換，這五組對照的輸入、標籤和結果都會保持原樣。故這個終點不能辨識實際結合的位置。它也不能支持 DNA、RNA、nanobody 或一般蛋白質已有共同生成能力的主張。PPI 和 nanobody 目前只有外部總量，沒有相同的逐列終點，跨來源分數留空。

## 檔案與重算

在專案根目錄以現有 .venv 執行。前三個命令將重算結果輸出為 JSON 至終端機。圖表讀取本輪留存的 JSON，需可用的中文字型。圖示版本採 Microsoft JhengHei。研究程式只輸出聚合結果。

~~~powershell
.\.venv\Scripts\python.exe 07_validation/reporting_bias/study.py
.\.venv\Scripts\python.exe 07_validation/reporting_bias/transfer.py
.\.venv\Scripts\python.exe 07_validation/evidence_catalog/catalog.py
.\.venv\Scripts\python.exe 07_validation/reporting_bias/plot.py
.\.venv\Scripts\python.exe -m pytest -q 07_validation/reporting_bias 07_validation/evidence_catalog
~~~

[五輪規則](../07_validation/reporting_bias/protocol.md) · [跨材料分析規則](../07_validation/reporting_bias/extension.md) · [原始分數、版本及雜湊](../07_validation/reporting_bias/results.json) · [轉移分析](../07_validation/reporting_bias/transfer_results.json) · [來源與統計單位](../07_validation/evidence_catalog/counts.json)
