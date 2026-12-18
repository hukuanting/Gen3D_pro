# PK/PD 與 ADMET 結果

本研究以 HD1--thrombin 複合物與 thrombin apo 結構為輸入，將 aptamer 生成長度設定為 1-40 nt，並以 all-site 設計流程取得 750 條去重候選序列。後續取生成模型排序前 10 條序列進入 PBPK/ADMET 模擬，分別比較未修飾條件與 PEG、PS、2'-OMe、GalNAc 組合修飾後的器官暴露變化。此設計可直接評估化學修飾是否改善候選序列在體內的保留時間，同時觀察其對腎臟、肝臟與其他非目標器官累積的影響。

整體而言，化學修飾後 Top 10 候選的 ADMET composite score 平均提升 2.16 倍，tumor AUC 平均提升 2.89 倍，kidney AUC 平均提升 2.57 倍，liver AUC 平均提升 2.74 倍；相對地，bladder amount AUC 降至未修飾條件的 0.015 倍。這表示 PEG 與核酸穩定化修飾能降低快速排除並提高系統性暴露，但其效果並非只侷限於目標組織，而是伴隨腎臟與肝臟暴露同步增加。因此，候選排序不能只依據 tumor exposure，而需同時考慮 kidney/liver burden 與毒性標記。

在改質條件下，排名最高的候選為 APT_05，其 composite score 由未修飾條件的 0.183 提升至 0.327。此候選的 tumor AUC 由 0.243 增加至 0.593 SUV*h，顯示修飾後目標組織暴露明顯提高；然而其 modified kidney AUC 與 liver AUC 分別為 1.205 與 0.808 SUV*h，仍提示非目標器官累積不可忽略。濃度時間曲線亦顯示，修飾後多數器官曲線的早期峰值與後續殘留皆高於未修飾條件，符合修飾後降解與排除速率下降的模型預期。

為了將 ADMET 中的 toxicity 概念整合到候選選擇，本研究在圖中加入 T 標記。T 標記代表該序列含有 CpG motif 或出現 human BLAST short-hit warning。Top 10 候選中共有 6/10 條被標記為 T，其中 5/10 條含 CpG motif，6/10 條具有短片段 human BLAST warning。由於本研究的 BLAST warning 多屬短序列比對，其意義應解讀為 early-stage off-target/toxicity alert，而非已確認的人體基因功能性結合。實務上，若某序列同時具有高 ADMET score 與 T 標記，應優先進行序列再設計或以修飾策略降低免疫刺激與潛在 off-target 風險。

綜合上述結果，化學修飾可明顯改善 aptamer 的體內暴露與保留，但也會放大非目標器官分布，因此本研究將 organ exposure matrix 與 T toxicity marker 一併呈現。此視覺化方式可使使用者快速比較不同候選在 tumor、kidney、liver 與其他器官的殘留差異，並在高暴露候選中排除具有明顯序列風險的分子。後續實驗驗證應優先針對高 tumor exposure、較低 kidney/liver burden、且無 T 標記或 T 風險可被修飾消除的候選進行。

## 圖說

圖 1. 化學修飾前後的器官濃度時間曲線。以改質後排名第一的 APT_05 為例，比較未修飾與 PEG+PS+2'-OMe+GalNAc 修飾後 0-60 分鐘內各器官 SUV-like concentration。圖中 T 代表 CpG 或 human BLAST toxicity warning。

圖 2. 化學修飾前後的器官殘留矩陣。橫軸為器官，縱軸為 Top 10 aptamer，排序依 modified ADMET rank。顏色代表 log1p(AUC)，左側 T 欄標示序列毒性警訊。
