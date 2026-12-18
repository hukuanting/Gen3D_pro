import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

def visualize_samples(sample_list):
    """
    sample_list: 包含不同維度 tensor 的列表，例如 [torch.ones(67, 33), ...]
    """
    # 定義 33 維特徵標籤 (根據 build_lock_feature_dataset.py 的定義)
    AA_3 = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", 
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
    PHYS_CHEM = ["Charge", "Hydro", "Donor", "Acceptor", "Aromatic", "SASA", "Surface", "B-factor", "Pocket"]
    GEOMETRY = ["Planarity", "Linearity", "Curvature", "Density"]
    FEATURE_LABELS = AA_3 + PHYS_CHEM + GEOMETRY

    num_samples = len(sample_list)
    if num_samples == 0:
        print("No samples to visualize.")
        return

    fig, axes = plt.subplots(1, num_samples, figsize=(8 * num_samples, 10), gridspec_kw={'width_ratios': [1] * num_samples})

    if num_samples == 1:
        axes = [axes]

    for i, data in enumerate(sample_list):
        if isinstance(data, torch.Tensor):
            matrix = data.cpu().numpy()
        else:
            matrix = data
        
        N, D = matrix.shape
        
        # 繪製熱圖
        sns.heatmap(matrix, ax=axes[i], cmap="viridis", cbar_kws={'label': 'Feature Value'})
        
        axes[i].set_title(f"Sample {i+1}\nShape: [{N}, {D}]")
        axes[i].set_ylabel("Residue Index")
        axes[i].set_xlabel("Features")
        
        # 設定 X 軸刻度，方便閱讀特徵名稱
        axes[i].set_xticks(np.arange(len(FEATURE_LABELS)) + 0.5)
        axes[i].set_xticklabels(FEATURE_LABELS, rotation=90, fontsize=8)
        
        # 畫出紅色的垂直分界線，區分三大類特徵
        axes[i].axvline(x=20, color='red', linestyle='--', alpha=0.8) # One-hot 結束
        axes[i].axvline(x=29, color='red', linestyle='--', alpha=0.8) # Phys/Chem 結束

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # --- 讀取指定的圖表文件 ---
    base_dir = Path(r"experiments/sandbox\full_pretrain_dataset_work\graphs")
    paths = [
        base_dir / "5EW2_all_d_S1.pt",
        base_dir / "5EW2_all_e_S1.pt"
    ]

    samples = []
    for p in paths:
        if p.exists():
            # 使用 weights_only=False 因為 gobj 是自定義字典結構
            data = torch.load(p, weights_only=False)
            # 提取特徵矩陣 'x'
            if 'x' in data:
                samples.append(data['x'])
            else:
                print(f"Key 'x' not found in {p}")
        else:
            print(f"File not found: {p}")

    if samples:
        visualize_samples(samples)
