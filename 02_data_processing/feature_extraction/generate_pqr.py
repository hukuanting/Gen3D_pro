"""
generate_pqr.py — PQR 檔案生成模組

使用 pdb2pqr 將 PDB/CIF 結構轉換為 PQR 格式。
這是計算靜電位 (APBS) 和氫鍵特徵的前置步驟。

輸出到: 03_training_data/pretrain_graph/pqr
"""

import os
import sys
import subprocess
import re
import logging
import argparse
from pathlib import Path
from typing import Union

# 設定日誌
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def fix_pqr_file(file_path: Union[str, Path]):
    """清理 PQR 檔案格式問題
    
    修復常見的格式問題，例如負號與數字之間缺少空格
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found at {file_path}")
    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
        cleaned_lines = []
        for line in lines:
            if line.startswith(('ATOM', 'HETATM')):
                # 確保數字和負號之間有空格 (例如 1.00-1.00 -> 1.00 -1.00)
                corrected_line = re.sub(r'(\d)-', r'\1 -', line.rstrip()) + '\n'
                cleaned_lines.append(corrected_line)
            elif line.strip() in ['TER', 'END', 'ENDMDL']:
                cleaned_lines.append(line)
        with open(file_path, 'w') as f:
            f.writelines(cleaned_lines)
        logger.debug(f"已修復 PQR 檔案: {file_path}")
    except Exception as e:
        raise RuntimeError(f"修復 PQR 檔案時發生錯誤 {file_path}: {e}")

def pdb_to_pqr(pdb_file: Union[str, Path], pqr_file: Union[str, Path]) -> bool:
    """將 PDB 檔案轉換為 PQR 格式"""
    try:
        # 確保輸出目錄存在
        os.makedirs(os.path.dirname(pqr_file), exist_ok=True)
        
        command = [
            "pdb2pqr30",
            "--ff=AMBER",
            "--nodebump",
            "--noopt",
            "--keep-chain",
            "--chain",
            str(pdb_file),
            str(pqr_file)
        ]
        
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=300  # 5 分鐘超時
        )
        
        if result.returncode != 0:
            logger.error(f"pdb2pqr 失敗 {pdb_file}: {result.stderr}")
            return False
        
        # 修復 PQR 檔案格式
        fix_pqr_file(pqr_file)
        logger.info(f"已生成 PQR: {pqr_file}")
        return True
        
    except subprocess.TimeoutExpired:
        logger.error(f"pdb2pqr 超時: {pdb_file}")
        return False
    except Exception as e:
        logger.error(f"pdb2pqr 錯誤: {e}")
        return False

def process_directory(input_dir: str, output_dir: str):
    """批次處理目錄"""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 查找 PDB 和 CIF
    files = sorted(list(input_path.glob('*.pdb')) + list(input_path.glob('*.cif')))
    
    if not files:
        logger.warning(f"在 {input_dir} 中未找到 PDB/CIF 檔案")
        return

    logger.info(f"找到 {len(files)} 個檔案，開始轉換...")
    
    success_count = 0
    for file in files:
        base_name = file.stem
        # 如果檔名包含 _minimized 或 _cleaned，可以考慮保留或去除，這裡直接用 stem
        # 輸出檔名: <base_name>.pqr
        output_file = output_path / f"{base_name}.pqr"
        
        if output_file.exists():
            logger.info(f"跳過已存在的 PQR: {output_file}")
            success_count += 1
            continue
            
        if pdb_to_pqr(file, output_file):
            success_count += 1
            
    logger.info(f"完成: 成功處理 {success_count}/{len(files)} 個檔案")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate PQR files from PDB/CIF using pdb2pqr')
    parser.add_argument('input', help='Input PDB/CIF file or directory')
    parser.add_argument('output', help='Output PQR file or directory')
    parser.add_argument('--dir', action='store_true', help='Process directory instead of single file')
    
    args = parser.parse_args()
    
    if args.dir:
        process_directory(args.input, args.output)
    else:
        # 單文件模式
        output_file = Path(args.output)
        if output_file.is_dir():
             # 如果輸出是目錄，則組合檔名
             input_stem = Path(args.input).stem
             output_file = output_file / f"{input_stem}.pqr"
             
        pdb_to_pqr(args.input, output_file)
