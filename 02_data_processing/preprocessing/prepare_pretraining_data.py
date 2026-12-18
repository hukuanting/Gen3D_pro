"""
prepare_pretraining_data.py — 預訓練資料圖構建主程式

此腳本僅負責將已預先計算好的特徵組合成 PyTorch Geometric 圖數據 (.pt 檔案)。
不再執行特徵提取或結構清理，請確保以下目錄中已有對應的特徵檔案：

輸入目錄 (預設):
- 03_training_data/pretrain_graph/minimized (基準結構)
- 03_training_data/pretrain_graph/sasa
- 03_training_data/pretrain_graph/hydrophobicity
- 03_training_data/pretrain_graph/hydrogen_bond
- 03_training_data/pretrain_graph/pocket
- 03_training_data/pretrain_graph/electric

輸出目錄:
- 03_training_data/pretrain_graph/graph
"""

import os
import sys
import logging
import glob
import concurrent.futures
import pickle
import numpy as np
import torch
from torch_geometric.data import Data
from Bio.PDB import PDBParser, MMCIFParser, NeighborSearch
from tqdm import tqdm
from pathlib import Path

# 添加專案根目錄到路徑
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 導入配置模組
from scripts.preprocessing.config import get_default_config

# 設置日誌
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('prepare_pretraining_data.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class GraphBuilder:
    """圖數據構建器"""
    
    def __init__(self, config):
        self.config = config
        self.pdb_parser = PDBParser(QUIET=True)
        self.cif_parser = MMCIFParser(QUIET=True)
        self.processed_dirs = config.processed_dirs
        
    def build_graph(self, base_name: str) -> Data:
        """從特徵檔案構建圖數據"""
        
        # 1. 讀取基準結構 (Minimized)
        # 優先查找 PDB，其次 CIF
        pdb_path = os.path.join(self.processed_dirs['minimized'], f"{base_name}_minimized.pdb")
        cif_path = os.path.join(self.processed_dirs['minimized'], f"{base_name}_minimized.cif")
        
        structure_path = None
        is_cif = False
        
        if os.path.exists(pdb_path):
            structure_path = pdb_path
        elif os.path.exists(cif_path):
            structure_path = cif_path
            is_cif = True
        else:
            raise FileNotFoundError(f"找不到基準結構檔案: {base_name} (在 minimized 目錄)")
            
        if is_cif:
            structure = self.cif_parser.get_structure(base_name, structure_path)
        else:
            structure = self.pdb_parser.get_structure(base_name, structure_path)
            
        atoms = list(structure.get_atoms())
        num_atoms = len(atoms)
        
        # 2. 提取原子坐標
        coords = np.array([atom.get_coord() for atom in atoms])
        pos = torch.tensor(coords, dtype=torch.float)
        
        # 3. 構建節點特徵
        node_features = []
        
        # (A) 基本原子特徵 (One-hot encoding of element)
        elements = ['C', 'N', 'O', 'S', 'H']
        atom_types = []
        for atom in atoms:
            element = atom.element.upper()
            if element not in elements:
                element = 'C' # Fallback
            atom_types.append(elements.index(element))
        
        type_feature = torch.zeros(num_atoms, len(elements))
        type_feature[range(num_atoms), atom_types] = 1.0
        node_features.append(type_feature)
        
        # (B) SASA (從 _sasa.pdb/cif B-factor 讀取)
        sasa_path = self._find_feature_file('sasa', base_name, '_sasa')
        sasa_values = self._read_bfactor_feature(sasa_path, num_atoms)
        node_features.append(torch.tensor(sasa_values, dtype=torch.float).view(-1, 1))
        
        # (C) Hydrophobicity (從 _hydrophobicity.pdb/cif B-factor 讀取)
        hydro_path = self._find_feature_file('hydrophobicity', base_name, '_hydrophobicity')
        hydro_values = self._read_bfactor_feature(hydro_path, num_atoms)
        node_features.append(torch.tensor(hydro_values, dtype=torch.float).view(-1, 1))
        
        # (D) Electric Potential (從 _electric.pdb B-factor 讀取)
        # 注意：calculate_electric.py 目前只輸出 .pdb 格式的映射結果
        electric_path = os.path.join(self.processed_dirs['electric'], f"{base_name}_electric.pdb")
        electric_values = self._read_bfactor_feature(electric_path, num_atoms)
        node_features.append(torch.tensor(electric_values, dtype=torch.float).view(-1, 1))
        
        # (E) Hydrogen Bond (從 _hbond.pkl 讀取)
        hbond_path = os.path.join(self.processed_dirs['hydrogen_bond'], f"{base_name}_hbond.pkl")
        hbond_feature = self._read_index_feature(hbond_path, num_atoms, ['donors', 'acceptors'])
        node_features.append(hbond_feature)
        
        # (F) Pocket (從 _pocket_atoms.pkl 讀取)
        pocket_path = os.path.join(self.processed_dirs['pocket'], f"{base_name}_pocket_atoms.pkl")
        pocket_feature = self._read_set_feature(pocket_path, num_atoms)
        node_features.append(pocket_feature)
        
        # 合併所有特徵
        x = torch.cat(node_features, dim=1)
        
        # 4. 構建邊 (基於距離)
        edge_index = self._build_edges(atoms, self.config.distance_cutoff)
        
        # 5. 創建 Data 對象
        data = Data(x=x, edge_index=edge_index, pos=pos)
        
        return data

    def _find_feature_file(self, feature_name, base_name, suffix):
        """查找特徵檔案 (PDB 或 CIF)"""
        dir_path = self.processed_dirs[feature_name]
        pdb_path = os.path.join(dir_path, f"{base_name}{suffix}.pdb")
        cif_path = os.path.join(dir_path, f"{base_name}{suffix}.cif")
        
        if os.path.exists(cif_path):
            return cif_path
        return pdb_path # Return PDB path even if not exists, let reader handle it

    def _read_bfactor_feature(self, pdb_path: str, num_atoms: int) -> np.ndarray:
        """從 PDB/CIF B-factor 讀取特徵"""
        if not os.path.exists(pdb_path):
            # logger.warning(f"特徵檔案不存在: {pdb_path}")
            return np.zeros(num_atoms)
        
        try:
            if str(pdb_path).endswith('.cif'):
                structure = self.cif_parser.get_structure('temp', pdb_path)
            else:
                structure = self.pdb_parser.get_structure('temp', pdb_path)
                
            values = [atom.get_bfactor() for atom in structure.get_atoms()]
            if len(values) != num_atoms:
                logger.warning(f"原子數量不匹配: {pdb_path} ({len(values)} vs {num_atoms})")
                return np.zeros(num_atoms)
            return np.array(values)
        except Exception as e:
            logger.error(f"讀取特徵失敗 {pdb_path}: {e}")
            return np.zeros(num_atoms)

    def _read_index_feature(self, pkl_path: str, num_atoms: int, keys: list) -> torch.Tensor:
        """從 PKL 讀取索引特徵 (Dict[key, Set[idx]])"""
        feature = torch.zeros(num_atoms, len(keys))
        if not os.path.exists(pkl_path):
            return feature
            
        try:
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)
            
            for i, key in enumerate(keys):
                indices = data.get(key, set())
                for idx in indices:
                    # 假設 idx 是 1-based atom serial，需要映射到 0-based index
                    # 簡單假設 serial - 1 = index (對於清理後的結構通常成立)
                    array_idx = idx - 1 
                    if 0 <= array_idx < num_atoms:
                        feature[array_idx, i] = 1.0
            return feature
        except Exception:
            return feature

    def _read_set_feature(self, pkl_path: str, num_atoms: int) -> torch.Tensor:
        """從 PKL 讀取集合特徵 (Set[idx])"""
        feature = torch.zeros(num_atoms, 1)
        if not os.path.exists(pkl_path):
            return feature
            
        try:
            with open(pkl_path, 'rb') as f:
                indices = pickle.load(f)
            
            for idx in indices:
                array_idx = idx - 1
                if 0 <= array_idx < num_atoms:
                    feature[array_idx, 0] = 1.0
            return feature
        except Exception:
            return feature

    def _build_edges(self, atoms, cutoff):
        """構建邊索引"""
        ns = NeighborSearch(atoms)
        pairs = ns.search_all(cutoff, level='A')
        
        edge_list = []
        atom_to_idx = {atom: i for i, atom in enumerate(atoms)}
        
        for a1, a2 in pairs:
            idx1 = atom_to_idx[a1]
            idx2 = atom_to_idx[a2]
            if idx1 != idx2:
                edge_list.append([idx1, idx2])
                edge_list.append([idx2, idx1]) # 無向圖
        
        if not edge_list:
            return torch.empty((2, 0), dtype=torch.long)
            
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        return edge_index


def process_single_complex(base_name: str, config) -> str:
    """處理單個複合物的圖構建"""
    processed_dirs = config.processed_dirs
    final_output = os.path.join(processed_dirs['graph'], f"{base_name}.pt")
    
    if os.path.exists(final_output):
        return f"SKIPPED: {base_name}"
        
    try:
        builder = GraphBuilder(config)
        graph_data = builder.build_graph(base_name)
        
        # 儲存
        torch.save(graph_data, final_output)
        return f"SUCCESS: {base_name}"
        
    except Exception as e:
        # logger.error(f"處理失敗 {base_name}: {e}", exc_info=True)
        return f"FAILURE: {base_name} - {e}"


def main():
    config = get_default_config()
    
    # 1. 初始化環境
    if not config.validate_config():
        logger.error("配置驗證失敗，請檢查環境設置")
        return
        
    config.create_directories()
    
    # 2. 獲取待處理檔案 (從 minimized 目錄獲取基準列表)
    minimized_dir = config.processed_dirs['minimized']
    # 查找所有 _minimized.pdb 或 _minimized.cif
    files = glob.glob(os.path.join(minimized_dir, "*_minimized.pdb")) + \
            glob.glob(os.path.join(minimized_dir, "*_minimized.cif"))
            
    if not files:
        logger.error(f"未找到基準結構檔案 (minimized): {minimized_dir}")
        return
        
    # 提取 base_name (去除 _minimized 後綴)
    base_names = set()
    for f in files:
        name = Path(f).stem
        if name.endswith('_minimized'):
            base_names.add(name[:-10]) # remove _minimized
            
    base_names = sorted(list(base_names))
    logger.info(f"找到 {len(base_names)} 個待處理結構")
    
    # 3. 並行處理
    max_workers = max(1, os.cpu_count() - 2)
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_name = {
            executor.submit(process_single_complex, name, config): name 
            for name in base_names
        }
        
        with tqdm(total=len(base_names), desc="Building Graphs") as pbar:
            for future in concurrent.futures.as_completed(future_to_name):
                name = future_to_name[future]
                try:
                    result = future.result()
                    if "FAILURE" in result:
                        logger.error(result)
                    # else:
                    #     logger.info(result)
                except Exception as e:
                    logger.error(f"未捕獲的異常 {name}: {e}")
                finally:
                    pbar.update(1)

    logger.info("所有圖構建任務完成")


if __name__ == "__main__":
    main()