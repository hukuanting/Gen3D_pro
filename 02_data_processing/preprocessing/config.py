"""
config.py — 預訓練資料處理流程配置管理模組

提供統一的配置管理，包含路徑配置、處理參數和環境檢查功能。
"""

import os
import shutil
import logging
import sys
from pathlib import Path
from typing import Dict, Optional
from dataclasses import dataclass, field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.archive.config import load_config
from scripts.archive.reader import iter_structure_files

logger = logging.getLogger(__name__)


@dataclass
class PretrainingConfig:
    """預訓練資料處理配置類"""
    
    # 基礎路徑配置
    project_root: str = field(default_factory=lambda: os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', '..')
    ))
    raw_data_dir: str = field(default_factory=lambda: str(load_config().pipeline_input("lock_features")))
    output_base_dir: str = field(default="03_training_data/pretrain_graph")
    
    # 處理參數
    energy_minimization_iterations: int = 100
    distance_cutoff: float = 5.0  # Å, for edge construction
    strict_mode: bool = True  # 只保留20種標準胺基酸
    
    # CUDA 版本
    cuda_version: str = "13.0"
    
    def __post_init__(self):
        """初始化後處理，設置完整路徑"""
        # 轉換為絕對路徑
        if not os.path.isabs(self.raw_data_dir):
            self.raw_data_dir = os.path.join(self.project_root, self.raw_data_dir)
        if not os.path.isabs(self.output_base_dir):
            self.output_base_dir = os.path.join(self.project_root, self.output_base_dir)
    
    @property
    def processed_dirs(self) -> Dict[str, str]:
        """獲取各步驟的輸出目錄字典"""
        return {
            'cleaned': os.path.join(self.output_base_dir, 'cleaned'),
            'minimized': os.path.join(self.output_base_dir, 'minimized'),
            'electric': os.path.join(self.output_base_dir, 'electric'),
            'sasa': os.path.join(self.output_base_dir, 'sasa'),
            'hydrophobicity': os.path.join(self.output_base_dir, 'hydrophobicity'),
            'hydrogen_bond': os.path.join(self.output_base_dir, 'hydrogen_bond'),
            'pocket': os.path.join(self.output_base_dir, 'pocket'),
            'pqr': os.path.join(self.output_base_dir, 'pqr'),
            'apbs_results': os.path.join(self.output_base_dir, 'apbs_results'),
            'graph': os.path.join(self.output_base_dir, 'graph'),
        }
    
    def create_directories(self):
        """創建所有必要的輸出目錄"""
        for dir_name, dir_path in self.processed_dirs.items():
            os.makedirs(dir_path, exist_ok=True)
            logger.info(f"確保目錄存在: {dir_path}")
    
    def check_dependencies(self) -> Dict[str, bool]:
        """檢查環境依賴
        
        Returns:
            Dict[str, bool]: 各依賴項的可用性狀態
        """
        dependencies = {}
        
        # 檢查 Python 套件
        try:
            import Bio
            dependencies['biopython'] = True
        except ImportError:
            dependencies['biopython'] = False
            logger.warning("BioPython 未安裝")
        
        try:
            from pdbfixer import PDBFixer
            dependencies['pdbfixer'] = True
        except ImportError:
            dependencies['pdbfixer'] = False
            logger.warning("PDBFixer 未安裝")
        
        try:
            import openmm
            dependencies['openmm'] = True
        except ImportError:
            dependencies['openmm'] = False
            logger.warning("OpenMM 未安裝")
        
        try:
            import torch
            dependencies['pytorch'] = True
        except ImportError:
            dependencies['pytorch'] = False
            logger.warning("PyTorch 未安裝")
        
        try:
            import torch_geometric
            dependencies['torch_geometric'] = True
        except ImportError:
            dependencies['torch_geometric'] = False
            logger.warning("PyTorch Geometric 未安裝")
        
        # 檢查外部工具
        dependencies['docker'] = shutil.which('docker') is not None
        if not dependencies['docker']:
            logger.warning("Docker 未找到（fpocket 需要）")
        
        dependencies['pdb2pqr'] = shutil.which('pdb2pqr30') is not None
        if not dependencies['pdb2pqr']:
            logger.warning("pdb2pqr30 未找到")
        
        # 檢查 APBS
        apbs_path = os.path.join(self.project_root, "third_party/APBS-3.0.0_Windows", "bin", "apbs.exe")
        dependencies['apbs'] = os.path.exists(apbs_path)
        if not dependencies['apbs']:
            logger.warning(f"APBS 未找到於: {apbs_path}")
        
        return dependencies
    
    def validate_config(self) -> bool:
        """驗證配置的有效性
        
        Returns:
            bool: 配置是否有效
        """
        # 檢查原始資料目錄是否存在
        if not os.path.exists(self.raw_data_dir):
            logger.error(f"原始資料目錄不存在: {self.raw_data_dir}")
            return False
        
        # 檢查是否有 CIF 檔案
        cif_files = iter_structure_files(self.raw_data_dir, formats=('mmcif',))
        if not cif_files:
            logger.error(f"在 {self.raw_data_dir} 中未找到 CIF 檔案")
            return False
        
        logger.info(f"找到 {len(cif_files)} 個 CIF 檔案")
        
        # 檢查關鍵依賴
        deps = self.check_dependencies()
        critical_deps = ['biopython', 'pdbfixer', 'openmm', 'pytorch', 'torch_geometric']
        missing_critical = [dep for dep in critical_deps if not deps.get(dep, False)]
        
        if missing_critical:
            logger.error(f"缺少關鍵依賴: {', '.join(missing_critical)}")
            return False
        
        return True
    
    def get_apbs_path(self) -> Optional[str]:
        """獲取 APBS 執行檔路徑"""
        apbs_path = os.path.join(self.project_root, "third_party/APBS-3.0.0_Windows", "bin", "apbs.exe")
        if os.path.exists(apbs_path):
            return apbs_path
        return None


def get_default_config() -> PretrainingConfig:
    """獲取預設配置"""
    return PretrainingConfig()


if __name__ == '__main__':
    # 測試配置
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    config = get_default_config()
    
    print("=" * 60)
    print("預訓練資料處理配置")
    print("=" * 60)
    print(f"專案根目錄: {config.project_root}")
    print(f"原始資料目錄: {config.raw_data_dir}")
    print(f"輸出基礎目錄: {config.output_base_dir}")
    print(f"\n處理參數:")
    print(f"  - 能量最小化迭代次數: {config.energy_minimization_iterations}")
    print(f"  - 距離閾值: {config.distance_cutoff} Å")
    print(f"  - 嚴格模式: {config.strict_mode}")
    print(f"  - CUDA 版本: {config.cuda_version}")
    
    print(f"\n輸出目錄:")
    for name, path in config.processed_dirs.items():
        print(f"  - {name}: {path}")
    
    print(f"\n環境檢查:")
    deps = config.check_dependencies()
    for dep, available in deps.items():
        status = "✓" if available else "✗"
        print(f"  {status} {dep}")
    
    print(f"\n配置驗證: {'通過' if config.validate_config() else '失敗'}")
