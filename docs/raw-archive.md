# 原始結構資料層：審查結果與使用方式

## 使用方式

```powershell
.venv\Scripts\python -m scripts.archive.batch scan                # 增量掃描，可隨時中斷後重跑
.venv\Scripts\python -m scripts.archive.batch scan --force        # 忽略 mtime，全部重新計算 SHA-256
.venv\Scripts\python -m scripts.archive.batch parse --sample 250  # 每類抽樣做完整 Biopython 解析
.venv\Scripts\python -m scripts.archive.batch parse --all         # 全部完整解析（數小時）
.venv\Scripts\python -m scripts.archive.batch report              # 驗收報告；未通過時 exit code 為 1
.venv\Scripts\python 02_data_processing\data_prep\run_pretrain_dataset_pipeline.py --input_dir protein_dna
```

| 模組 | 職責 |
| --- | --- |
| `configs/archive.toml` | 資料目錄、預期數量、各流程可接受的類別、批次參數 |
| `02_data_processing/archive/config.py` | 讀取設定；路徑一律由專案根目錄解析，與執行位置無關 |
| `02_data_processing/archive/reader.py` | 檔名與 ID、列檔、開檔、解析（`.cif`、`.cif.gz`、`.pdb`、`.pdb.gz`） |
| `02_data_processing/archive/integrity.py` | 單檔串流驗證 |
| `02_data_processing/archive/registry.py` | SQLite 索引：`01_raw_data/bibliography/structure_registry.sqlite3` |
| `02_data_processing/archive/batch.py` | 平行執行、重試、崩潰隔離、續跑 |
| `02_data_processing/archive/report.py` | 驗收報告：`07_validation/archive/reports/` |

新程式需要讀原始檔時，使用 `iter_structure_files`、`structure_id`、`parse_structure`。
不要對原始檔使用 `Path.suffix` 或 `Path.stem`：`1ABC.cif.gz` 會得到 `.gz` 與 `1ABC.cif`。

## 資料位置

四類 `.cif.gz` 位於 `D:/mLab_data/rcsb/complexes_by_type`，由 `archive.toml` 的 `archive_root` 指定。
再次搬移時：修改 `archive_root`，以 `Registry.relocate(舊路徑, 新路徑)` 更新索引，然後執行 `scan --force`。
內容若與搬移前不同，會出現在 `versions`。

## 驗證內容

每個檔案完整讀取一次：壓縮檔 SHA-256、解壓內容 SHA-256（換行正規化）、gzip CRC、UTF-8、
檔名與 `data_`／`_entry.id` 一致、每列原子的欄位數、檔尾完整、聚合物組成符合類別、修訂版本。
另外比對 `ids.txt`、`manifest.csv` 與磁碟內容。

- 錯誤（`failed`）：檔案不可信。每次掃描都會重試，並在 `failures` 留下紀錄。
- 警告（`warning`）：檔案完好，但使用前要注意，例如 `coarse_grained`（只有球體、沒有原子座標）。
- 檔案內容若改變，舊的 SHA-256 與版本會保留在 `versions`。
- 只有作業系統層級的 I/O 錯誤會自動重試；損毀的內容不會。

## Phase 1 審查：既有程式讀取 `.cif.gz` 的問題

未發現寫死的磁碟機絕對路徑。實際問題是相對路徑依賴執行位置，以及以下各點。

| 問題 | 影響 | 位置 | 處理 |
| --- | --- | --- | --- |
| `glob("*.cif")` | 新資料一筆都找不到 | 特徵建置、`00`、`01`、序列擷取、`config.py` | 改用 `iter_structure_files` |
| `suffix == ".cif"` 否則當 PDB | `.cif.gz` 被送進 PDB parser | `00`、`01`、`03`、序列擷取 | 改用 `parse_structure` |
| `path.stem` 當作 PDB ID | ID 變成 `1ABC.cif`，篩選與續跑失效 | 同上 | 改用 `structure_id` |
| 以系統編碼（cp950）開檔 | 非 ASCII 文字失敗或變亂碼 | 所有 Biopython 路徑呼叫 | 一律 UTF-8 |
| 例外被靜默略過 | 失敗檔案無紀錄 | `extract_aptamer_sequences.py` | 輸出錯誤與失敗數 |
| 子程序使用相對 script 路徑 | 不在根目錄執行就失敗 | `build_pretrain_hard_negatives.py` | 改為絕對路徑 |
| 預設輸入散落三處 | 難以切換資料 | `build_lock_…`、`run_pretrain_…`、`config.py` | 集中到 `archive.toml` |

只讀取中間產物（`_clean`、`_minimized`、PQR）或 finetune 資料的 script 沒有修改。

## 已知限制

- **整合式模型（PDB-IHM，`method = integrative`）** 有些缺少插入碼、B-factor 或 occupancy。讀取器只補這三個可選值
  （無插入碼、B = 0.0、occupancy = 1.0），並記在 `structure.xtra["defaulted"]` 與 `parses.detail`；使用 B-factor 或 occupancy 時須排除。
  沒有殘基編號的配體原子會被 Biopython 略過，數量記在 `parses.unnumbered_atoms`（目前僅 9A0B）。
- **讀取通用，特徵不通用。** 鎖定特徵流程只理解蛋白質–DNA 介面，`00_extract_DNA.py` 會把 RNA 的
  A/C/G/U 也算成 DNA。`archive.toml` 的 `[pipelines]` 因此會拒絕不適用的類別。
- **預設輸入仍是 `legacy_dna`**，以維持既有 checkpoint 的可重現性。
- **PDB 格式中間檔**不支援多字元鏈 ID 或超過 99,999 個原子；大型複合體在 `03_interface.py` 可能失敗。
- **特徵輸出順序受 `PYTHONHASHSEED` 影響**（改造前已存在）。比較兩次輸出時須固定此變數。
- `legacy_dna` 內有 4 個 `temp_*.cif` 殘留檔，其中 `temp_8XAX.cif` 被截斷。
- 下載時使用的查詢參數沒有被記錄；registry 只能保存下載器、`ids.txt` 與 `manifest.csv` 的 SHA-256。
