"""
PDB 檔案下載狀態檢查工具

此指令稿用於：
1. 比較 all.csv 中的 PDB 檔案與已下載的檔案
2. 列出缺失的檔案
3. 列出多餘的檔案
4. 生成報告並保存到文件
"""

import os
import csv
import json
from pathlib import Path
from typing import Set, Tuple, Dict
from datetime import datetime


class PDBDownloadChecker:
    """檢查 PDB 檔案下載狀態的類"""
    
    def __init__(self, csv_file: str, pdb_dir: str):
        """
        初始化檢查器
        
        Args:
            csv_file: CSV 檔案路徑
            pdb_dir: PDB 結構目錄路徑
        """
        self.csv_file = csv_file
        self.pdb_dir = pdb_dir
        self.csv_pdb_files: Set[str] = set()
        self.dir_pdb_files: Set[str] = set()
        self.missing_files: Set[str] = set()
        self.extra_files: Set[str] = set()
    
    def read_csv_pdb_files(self) -> Set[str]:
        """
        從 CSV 檔案讀取 PDB 檔案名稱
        
        Returns:
            Set[str]: PDB 檔案名稱的集合
        """
        pdb_files = set()
        try:
            with open(self.csv_file, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                header = next(reader)  # 跳過標題
                
                # 找出 PDB 欄位的索引
                pdb_column_idx = -1
                if 'PDB' in header:
                    pdb_column_idx = header.index('PDB')
                else:
                    # 如果沒有 PDB 欄位標題，假設是最後一欄
                    pdb_column_idx = len(header) - 1
                
                for row_num, row in enumerate(reader, start=2):
                    if len(row) > pdb_column_idx:
                        pdb_file = row[pdb_column_idx].strip()
                        if pdb_file.endswith('.pdb'):
                            pdb_files.add(pdb_file)
            
            self.csv_pdb_files = pdb_files
            print(f"✓ 從 CSV 讀取 {len(pdb_files)} 個 PDB 檔案")
            return pdb_files
        
        except FileNotFoundError:
            print(f"✗ 找不到 CSV 檔案: {self.csv_file}")
            return set()
        except Exception as e:
            print(f"✗ 讀取 CSV 檔案時出錯: {e}")
            return set()
    
    def read_directory_pdb_files(self) -> Set[str]:
        """
        從目錄讀取 PDB 檔案名稱
        
        Returns:
            Set[str]: 目錄中 PDB 檔案名稱的集合
        """
        pdb_files = set()
        try:
            if not os.path.exists(self.pdb_dir):
                print(f"✗ 找不到目錄: {self.pdb_dir}")
                return set()
            
            for file in os.listdir(self.pdb_dir):
                if file.endswith('.pdb'):
                    pdb_files.add(file)
            
            self.dir_pdb_files = pdb_files
            print(f"✓ 從目錄讀取 {len(pdb_files)} 個 PDB 檔案")
            return pdb_files
        
        except Exception as e:
            print(f"✗ 讀取目錄時出錯: {e}")
            return set()
    
    def compare_files(self) -> Tuple[Set[str], Set[str]]:
        """
        比較 CSV 和目錄中的檔案
        
        Returns:
            Tuple[Set[str], Set[str]]: (缺失的檔案, 多餘的檔案)
        """
        self.missing_files = self.csv_pdb_files - self.dir_pdb_files
        self.extra_files = self.dir_pdb_files - self.csv_pdb_files
        
        return self.missing_files, self.extra_files
    
    def print_report(self) -> None:
        """打印詳細報告"""
        print("\n" + "="*70)
        print("PDB 檔案下載狀態報告".center(70))
        print("="*70)
        
        print(f"\n📊 統計數據:")
        print(f"  • CSV 中的 PDB 檔案:        {len(self.csv_pdb_files):>3} 個")
        print(f"  • pdb_structures 中的檔案: {len(self.dir_pdb_files):>3} 個")
        print(f"  • 缺失的檔案:              {len(self.missing_files):>3} 個")
        print(f"  • 多餘的檔案:              {len(self.extra_files):>3} 個")
        
        # 缺失的檔案
        if self.missing_files:
            print(f"\n❌ 缺失的檔案 ({len(self.missing_files)}):")
            for f in sorted(self.missing_files):
                print(f"  • {f}")
        else:
            print(f"\n✅ 所有檔案都已下載!")
        
        # 多餘的檔案
        if self.extra_files:
            print(f"\n⚠️  多餘的檔案 ({len(self.extra_files)}):")
            sorted_extra = sorted(self.extra_files)
            for f in sorted_extra[:10]:
                print(f"  • {f}")
            if len(self.extra_files) > 10:
                print(f"  ... 還有 {len(self.extra_files) - 10} 個檔案")
        
        print("\n" + "="*70 + "\n")
    
    def save_report_json(self, output_file: str) -> None:
        """
        將報告保存為 JSON 格式
        
        Args:
            output_file: 輸出檔案路徑
        """
        report = {
            "timestamp": datetime.now().isoformat(),
            "statistics": {
                "csv_files_count": len(self.csv_pdb_files),
                "directory_files_count": len(self.dir_pdb_files),
                "missing_files_count": len(self.missing_files),
                "extra_files_count": len(self.extra_files)
            },
            "missing_files": sorted(list(self.missing_files)),
            "extra_files": sorted(list(self.extra_files))
        }
        
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            print(f"✓ 報告已保存到: {output_file}")
        except Exception as e:
            print(f"✗ 保存報告時出錯: {e}")
    
    def save_report_txt(self, output_file: str) -> None:
        """
        將報告保存為文本格式
        
        Args:
            output_file: 輸出檔案路徑
        """
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write("="*70 + "\n")
                f.write("PDB 檔案下載狀態報告\n".center(70))
                f.write("="*70 + "\n\n")
                
                f.write(f"生成時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                f.write("📊 統計數據:\n")
                f.write(f"  • CSV 中的 PDB 檔案:        {len(self.csv_pdb_files):>3} 個\n")
                f.write(f"  • pdb_structures 中的檔案: {len(self.dir_pdb_files):>3} 個\n")
                f.write(f"  • 缺失的檔案:              {len(self.missing_files):>3} 個\n")
                f.write(f"  • 多餘的檔案:              {len(self.extra_files):>3} 個\n\n")
                
                if self.missing_files:
                    f.write(f"❌ 缺失的檔案 ({len(self.missing_files)}):\n")
                    for file in sorted(self.missing_files):
                        f.write(f"  • {file}\n")
                else:
                    f.write("✅ 所有檔案都已下載!\n")
                
                f.write("\n")
                if self.extra_files:
                    f.write(f"⚠️  多餘的檔案 ({len(self.extra_files)}):\n")
                    for file in sorted(self.extra_files):
                        f.write(f"  • {file}\n")
                
                f.write("\n" + "="*70 + "\n")
            
            print(f"✓ 報告已保存到: {output_file}")
        except Exception as e:
            print(f"✗ 保存報告時出錯: {e}")


def main():
    """主函數"""
    # 設定檔案路徑
    project_root = Path(__file__).resolve().parents[2]
    csv_file = project_root / "01_raw_data/finetune" / "all.csv"
    pdb_dir = project_root / "01_raw_data/finetune" / "pdb_structures"
    
    # 建立檢查器實例
    checker = PDBDownloadChecker(str(csv_file), str(pdb_dir))
    
    # 執行檢查
    print("開始檢查 PDB 檔案下載狀態...\n")
    checker.read_csv_pdb_files()
    checker.read_directory_pdb_files()
    checker.compare_files()
    
    # 打印報告
    checker.print_report()
    
    # 保存報告
    report_dir = project_root / "reports"
    report_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checker.save_report_json(str(report_dir / f"pdb_check_{timestamp}.json"))
    checker.save_report_txt(str(report_dir / f"pdb_check_{timestamp}.txt"))


if __name__ == "__main__":
    main()
