"""
calculate_hydrogen_bond.py — 氫鍵供體/受體識別模組

從 PQR 檔案識別氫鍵供體和受體。
基於原子類型和電荷判斷。

輸出到: 03_training_data/pretrain_graph/hydrogen_bond
"""

import os
import logging
from pathlib import Path
from typing import Union, Set, Tuple, Dict
import pickle

logger = logging.getLogger(__name__)

__all__ = ['identify_hbond_features', 'process_pqr_file', 'process_directory']


# 氫鍵供體原子（可以提供氫原子）
HBOND_DONOR_ATOMS = {
    'N',   # 胺基氮
    'O',   # 羥基氧（如 Ser, Thr, Tyr）
    'S',   # 巰基硫（如 Cys）
}

# 氫鍵受體原子（可以接受氫鍵）
HBOND_ACCEPTOR_ATOMS = {
    'O',   # 羰基氧、羥基氧
    'N',   # 某些氮（如組氨酸）
    'S',   # 某些硫
}


def parse_pqr_line(line: str) -> Dict:
    """解析 PQR 檔案的一行
    
    Args:
        line: PQR 檔案的一行
        
    Returns:
        Dict: 包含原子信息的字典
    """
    if not line.startswith(('ATOM', 'HETATM')):
        return None
    
    try:
        import re

        def parse_resseq_token(token: str):
            """
            Parse residue sequence token robustly:
            - "133" -> (133, "")
            - "133A" -> (133, "A")
            - "-1B" -> (-1, "B")
            """
            tok = token.strip()
            m = re.match(r"^(-?\d+)([A-Za-z]?)$", tok)
            if not m:
                raise ValueError(f"invalid_resseq_token:{tok}")
            return int(m.group(1)), (m.group(2) or "")

        parts = line.split()
        # PQR format with chain: ATOM Serial AtomName ResName ChainID ResSeq X Y Z Charge Radius
        # PQR format without chain: ATOM Serial AtomName ResName ResSeq X Y Z Charge Radius
        # Also observed: insertion-code suffixed residue index like "133A".
        if len(parts) < 10:
            return None

        record_type = parts[0]
        atom_serial = int(parts[1])
        atom_name = parts[2]
        residue_name = parts[3]
        residue_icode = ""

        if len(parts) >= 11:
            # Standard case with separate chain + residue token
            chain_id = parts[4]
            residue_seq, residue_icode = parse_resseq_token(parts[5])
            x = float(parts[6])
            y = float(parts[7])
            z = float(parts[8])
            charge = float(parts[9])
            radius = float(parts[10])
        elif len(parts) == 10:
            # Could be no chain OR concatenated chain+resseq(+icode), e.g. A2678 / A133A
            chain_res = parts[4]
            match = re.match(r"^([A-Za-z0-9]+?)(-?\d+)([A-Za-z]?)$", chain_res)
            if match:
                chain_id = match.group(1)
                residue_seq = int(match.group(2))
                residue_icode = match.group(3) or ""
                x = float(parts[5])
                y = float(parts[6])
                z = float(parts[7])
                charge = float(parts[8])
                radius = float(parts[9])
            else:
                # No chain ID
                chain_id = ""
                residue_seq, residue_icode = parse_resseq_token(parts[4])
                x = float(parts[5])
                y = float(parts[6])
                z = float(parts[7])
                charge = float(parts[8])
                radius = float(parts[9])
        else:
            return None

        atom_info = {
            'record_type': record_type,
            'atom_serial': atom_serial,
            'atom_name': atom_name,
            'residue_name': residue_name,
            'chain_id': chain_id,
            'residue_seq': residue_seq,
            'residue_icode': residue_icode,
            'x': x,
            'y': y,
            'z': z,
            'charge': charge,
            'radius': radius,
        }
        
        # 提取元素符號（通常是原子名稱的第一個字母）
        element = atom_name[0] if atom_name else ''
        atom_info['element'] = element
        
        return atom_info
    except (ValueError, IndexError) as e:
        logger.warning(f"無法解析 PQR 行: {line.strip()}, 錯誤: {e}")
        return None


def identify_hbond_features(pqr_file: Union[str, Path]) -> Tuple[Set[int], Set[int]]:
    """識別氫鍵供體和受體原子
    
    Args:
        pqr_file: PQR 檔案路徑
        
    Returns:
        Tuple[Set[int], Set[int]]: (供體原子序號集合, 受體原子序號集合)
    """
    donors = set()
    acceptors = set()
    
    try:
        with open(pqr_file, 'r') as f:
            for line in f:
                atom_info = parse_pqr_line(line)
                if atom_info is None:
                    continue
                
                element = atom_info['element']
                atom_serial = atom_info['atom_serial']
                atom_name = atom_info['atom_name']
                
                # 判斷是否為供體
                # N-H, O-H, S-H 都可能是供體
                if element in HBOND_DONOR_ATOMS:
                    # 進一步檢查原子名稱
                    if element == 'N':
                        # 主鏈氮和側鏈氮都可能是供體
                        donors.add(atom_serial)
                    elif element == 'O' and ('H' in atom_name or atom_name in ['OG', 'OG1', 'OH']):
                        # 羥基氧
                        donors.add(atom_serial)
                    elif element == 'S' and 'G' in atom_name:
                        # 巰基硫
                        donors.add(atom_serial)
                
                # 判斷是否為受體
                # 羰基氧、某些氮都可能是受體
                if element in HBOND_ACCEPTOR_ATOMS:
                    if element == 'O':
                        # 大多數氧都可以是受體
                        acceptors.add(atom_serial)
                    elif element == 'N' and atom_name in ['ND1', 'NE2', 'NZ']:
                        # 某些側鏈氮
                        acceptors.add(atom_serial)
        
        logger.info(f"識別到 {len(donors)} 個氫鍵供體, {len(acceptors)} 個氫鍵受體")
        return donors, acceptors
        
    except Exception as e:
        logger.error(f"處理 PQR 檔案時發生錯誤: {e}")
        return set(), set()


def save_hbond_features(donors: Set[int], acceptors: Set[int], output_file: Union[str, Path]):
    """儲存氫鍵特徵到檔案
    
    Args:
        donors: 供體原子序號集合
        acceptors: 受體原子序號集合
        output_file: 輸出檔案路徑
    """
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    data = {
        'donors': donors,
        'acceptors': acceptors
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(data, f)
    
    logger.info(f"已儲存氫鍵特徵到: {output_file}")


def process_pqr_file(pqr_file: Union[str, Path], output_dir: Union[str, Path]) -> bool:
    """處理單個 PQR 檔案
    
    Args:
        pqr_file: 輸入 PQR 檔案路徑
        output_dir: 輸出目錄
        
    Returns:
        bool: 是否成功
    """
    try:
        pqr_path = Path(pqr_file)
        base_name = pqr_path.stem
        
        # 識別氫鍵特徵
        donors, acceptors = identify_hbond_features(pqr_file)
        
        # 儲存結果
        output_file = Path(output_dir) / f"{base_name}_hbond.pkl"
        save_hbond_features(donors, acceptors, output_file)
        
        return True
        
    except Exception as e:
        logger.error(f"處理 {pqr_file} 時發生錯誤: {e}")
        return False


def process_directory(input_dir: Union[str, Path], output_dir: Union[str, Path]) -> int:
    """批次處理目錄中的所有 PQR 檔案
    
    Args:
        input_dir: 輸入目錄
        output_dir: 輸出目錄
        
    Returns:
        int: 成功處理的檔案數量
    """
    input_path = Path(input_dir)
    pqr_files = sorted(input_path.glob('*.pqr'))
    
    if not pqr_files:
        logger.warning(f"在 {input_dir} 中未找到 PQR 檔案")
        return 0
    
    success_count = 0
    for pqr_file in pqr_files:
        if process_pqr_file(pqr_file, output_dir):
            success_count += 1
    
    logger.info(f"完成: 成功處理 {success_count}/{len(pqr_files)} 個檔案")
    return success_count


if __name__ == '__main__':
    import argparse
    
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    parser = argparse.ArgumentParser(description='Identify hydrogen bond donors and acceptors from PQR files')
    parser.add_argument('input', help='Input PQR file or directory')
    parser.add_argument('--output-dir', required=True, help='Output directory for hydrogen bond features')
    parser.add_argument('--dir', action='store_true', help='Process directory instead of single file')
    
    args = parser.parse_args()
    
    if args.dir:
        process_directory(args.input, args.output_dir)
    else:
        process_pqr_file(args.input, args.output_dir)
