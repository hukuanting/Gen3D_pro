"""
calculate_hydrophobicity.py — 疏水性計算模組

使用 Kyte-Doolittle 量表計算蛋白質殘基的疏水性。
將疏水性值寫入 PDB 檔案的 B-factor 欄位，方便後續特徵提取或視覺化。

輸出: 帶有疏水性 B-factor 的 PDB 檔案
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Union, Dict

from Bio import PDB
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.PDBIO import PDBIO

# 設定日誌
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Kyte-Doolittle 疏水性量表
# 數值越大代表越疏水 (Hydrophobic)，越小代表越親水 (Hydrophilic)
KYTE_DOOLITTLE_SCALE = {
    'ALA': 1.8, 'ARG': -4.5, 'ASN': -3.5, 'ASP': -3.5, 'CYS': 2.5,
    'GLN': -3.5, 'GLU': -3.5, 'GLY': -0.4, 'HIS': -3.2, 'ILE': 4.5,
    'LEU': 3.8, 'LYS': -3.9, 'MET': 1.9, 'PHE': 2.8, 'PRO': -1.6,
    'SER': -0.8, 'THR': -0.7, 'TRP': -0.9, 'TYR': -1.3, 'VAL': 4.2
}

def get_hydrophobicity(resname: str) -> float:
    """獲取殘基的疏水性值，若未知則返回 0.0"""
    # 處理非標準殘基名稱 (例如 HID, HIE 等)
    resname = resname.upper()
    if resname in KYTE_DOOLITTLE_SCALE:
        return KYTE_DOOLITTLE_SCALE[resname]
    
    # 嘗試映射常見的質子化狀態
    mapping = {
        'HID': 'HIS', 'HIE': 'HIS', 'HIP': 'HIS',
        'ASH': 'ASP', 'GLH': 'GLU', 'LYN': 'LYS',
        'CYX': 'CYS'
    }
    if resname in mapping:
        return KYTE_DOOLITTLE_SCALE[mapping[resname]]
        
    return 0.0

def calculate_hydrophobicity(input_pdb: Union[str, Path], output_pdb: Union[str, Path]) -> bool:
    """
    計算 PDB 檔案中每個原子的疏水性，並將其寫入 B-factor 欄位。
    
    Args:
        input_pdb: 輸入 PDB 檔案路徑
        output_pdb: 輸出 PDB 檔案路徑
        
    Returns:
        bool: 是否成功
    """
    try:
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure('protein', str(input_pdb))
        
        # 遍歷所有殘基並更新 B-factor
        for model in structure:
            for chain in model:
                for residue in chain:
                    # 跳過水分子和雜原子
                    if residue.id[0] != ' ':
                        continue
                        
                    hydrophobicity = get_hydrophobicity(residue.resname)
                    
                    # 將該殘基下所有原子的 B-factor 設為疏水性值
                    for atom in residue:
                        atom.set_bfactor(hydrophobicity)
        
        # 儲存結果
        io = PDBIO()
        io.set_structure(structure)
        
        # 確保輸出目錄存在
        output_path = Path(output_pdb)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        io.save(str(output_pdb))
        logger.info(f"已生成疏水性 PDB: {output_pdb}")
        return True
        
    except Exception as e:
        logger.error(f"處理 {input_pdb} 時發生錯誤: {e}")
        return False

def process_directory(input_dir: str, output_dir: str):
    """批次處理目錄"""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    files = sorted(list(input_path.glob('*.pdb')) + list(input_path.glob('*.cif')))
    if not files:
        logger.warning(f"在 {input_dir} 中未找到 PDB/CIF 檔案")
        return

    success_count = 0
    for file in files:
        # 保持原始檔名，但確保副檔名為 .pdb (因為我們輸出的是 PDB 格式)
        output_file = output_path / (file.stem + ".pdb")
        if calculate_hydrophobicity(file, output_file):
            success_count += 1
            
    logger.info(f"完成: 成功處理 {success_count}/{len(files)} 個檔案")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Calculate hydrophobicity and save to PDB B-factor column')
    parser.add_argument('input', help='Input PDB file or directory')
    parser.add_argument('output', help='Output PDB file or directory')
    parser.add_argument('--dir', action='store_true', help='Process directory instead of single file')
    
    args = parser.parse_args()
    
    if args.dir:
        process_directory(args.input, args.output)
    else:
        calculate_hydrophobicity(args.input, args.output)