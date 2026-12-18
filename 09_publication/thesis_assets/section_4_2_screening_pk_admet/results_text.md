# 4.2 篩選流程與 4.3 PK/PD、ADMET 結果文字

## 可直接放入論文的結果段落

### 4.2 篩選流程

本研究先以蛋白質結構中的兩個候選結合區域進行序列生成，兩個 site 共產生 539 條原始序列；經長度限制（14-40 nt）後保留 477 條，去重後得到 477 條 all-site candidate pool。後續取排名前 10 條進入 PBPK/ADMET 模擬，並以結合親和力、結構摺疊、專一性、末端保護與可開發性指標整合成最終候選報告。最終報告保留 3 條序列，長度介於 24-31 nt，預測 Kd 介於 7.50-7.91 nM，composite score 介於 0.770-0.789。

最終候選的 specificity distance 落在 1.25-1.27，顯示模型在候選序列間仍能維持一定程度的目標區分能力。然而，三條候選在未修飾條件下皆被標記為 renal risk = HIGH，且 MD 狀態為 WASHED_AWAY；因此本研究將 Add 40kDa PEG 納入後續 PK/ADMET 改質策略，作為降低快速腎清除與提高體內穩定性的必要步驟。

### 4.3 PK/PD 與 ADMET 結果

PBPK 模擬比較未修飾序列與 peg/ps/ome/galnac 改質後的差異。改質後的平均 composite score 為未修飾條件的 2.13 倍；未修飾組最佳候選為 APT_01（score = 0.183），改質組最佳候選為 APT_08（score = 0.327），而 APT_08 在未修飾條件下的 score 為 0.176。此結果表示化學改質會改變候選序列的相對優先順序，而非只等比例提高所有序列的排序分數。

PK 參數方面，改質後平均分布體積約為 baseline 的 2.24 倍，降解速率 kdeg 降至 baseline 的 0.074 倍，對應的估計半衰期約增加 13.46 倍；bioavailability 提高為 1.15 倍，而 ka 降至 0.50 倍。序列層級的 nuclease stability score 由平均 0.276 提升至 0.926，支持 peg/ps/ome/galnac 改質主要透過降低降解速率與腎排除負荷來改善系統性暴露。

組織暴露方面，改質後 tumor AUC 平均提高 2.87 倍，kidney AUC 平均提高 2.54 倍，liver AUC 平均提高 2.72 倍；相對地，bladder amount AUC 平均降至 baseline 的 0.015 倍。tumor/kidney AUC ratio 由 0.440 提升至 0.496，代表目標組織暴露與腎臟暴露之間的相對比例有小幅改善。不過，kidney 與 liver AUC 仍隨整體暴露同步上升，因此改質結果應解讀為提高穩定性與全身暴露的模擬證據，而非已完全解決腎臟分布問題。

本節的 tumor 與 pancreas compartment 在來源檔中被標記為 inferred/surrogate extension，因此應作為相對排序與假設生成使用；正式論文中可明確寫成「PBPK-based in silico prioritization」，避免將其表述為實驗性藥效驗證。

## 圖說

**圖 4.2-1. Computational screening workflow.** 由蛋白質結合位點出發，經序列生成、長度篩選、all-site 去重、Top 10 PBPK/ADMET 模擬與最終多指標候選篩選，整理本研究的候選序列縮減流程。

**圖 4.2-2. Final candidate profiles.** 上半部顯示最終三條候選的 composite score，下半部以 heatmap 呈現 affinity、folding、specificity 與 end protection 四項正規化分數。三條候選的預測 Kd 皆落在低 nM 等級，但未修飾條件下仍有 high renal risk 與 MD wash-away 註記。

**圖 4.3-1. Modification-induced PK parameter shifts.** 每個點代表一條 aptamer，縱軸為 log2(modified/baseline)。改質後 Vd 與 bioavailability 上升，kdeg 與 ka 下降，符合穩定性提升與吸收/清除動態改變的模型預期。

**圖 4.3-2. ADMET composite ranking and organ AUC.** 左圖比較十條候選在未修飾與改質後的 ADMET composite score；右圖列出改質組排名前五名候選在 tumor、kidney 與 liver 的 AUC。改質提升 target exposure，但 kidney/liver 暴露亦同步增加。

**圖 4.3-3. Organ-level AUC fold-change after modification.** Heatmap 顯示各器官 AUC 的 log2 fold-change。大多數組織暴露上升，而 bladder burden 明顯下降，顯示改質主要影響腎排除與全身保留時間。

**圖 4.3-4. Target exposure versus kidney exposure.** 箭頭連接同一條 aptamer 在 baseline 與 modified 條件下的位置。改質後候選普遍往較高 tumor AUC 與較高 kidney AUC 移動，tumor/kidney 比值略有改善但仍需後續實驗確認。

## 產出檔案

- `figures/res_fig_4_2_screening_funnel.png`
- `figures/res_fig_4_2_final_candidate_profiles.png`
- `figures/res_fig_4_3_pk_parameter_shift.png`
- `figures/res_fig_4_3_admet_ranking.png`
- `figures/res_fig_4_3_organ_auc_fold_change.png`
- `figures/res_fig_4_3_tumor_kidney_exposure.png`
- `tables/final_candidate_summary.csv`
- `tables/pk_admet_paired_summary.csv`
