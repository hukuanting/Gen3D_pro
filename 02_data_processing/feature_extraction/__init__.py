"""
feature_extraction 工具包

包含用於特徵提取的各種工具模組，包括：
- clean_pdb_complexes: PDB 文件清理與能量最小化
- calculate_sas: 溶劑可及表面積計算
- calculate_hydrophobicity: 疏水性計算
- generate_esm_embeddings: ESM 嵌入生成
- read_fasta: FASTA 文件讀取
"""

__version__ = "1.0.0"
__all__ = [
    'clean_pdb_complexes',
]
