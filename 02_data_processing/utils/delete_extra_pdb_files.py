"""
刪除多餘 PDB 檔案的工具

此指令稿用於：
1. 識別多餘的 PDB 檔案（在目錄中但不在 CSV 中的檔案）
2. 備份這些檔案（可選）
3. 刪除多餘的檔案
"""

import os
import csv
import json
import shutil
from pathlib import Path
from typing import Set, List
from datetime import datetime


class ExtraFilesDeleter:
    """刪除多餘 PDB 檔案的類"""
    
    def __init__(self, csv_file: str, pdb_dir: str, backup_dir: str = None):
        """
        初始化刪除器
        
        Args:
            csv_file: CSV 檔案路徑
            pdb_dir: PDB 結構目錄路徑
            backup_dir: 備份目錄路徑（可選）
        """
        self.csv_file = csv_file
        self.pdb_dir = pdb_dir
        self.backup_dir = backup_dir
        self.csv_pdb_files: Set[str] = set()
        self.dir_pdb_files: Set[str] = set()
        self.extra_files: Set[str] = set()
        self.deleted_files: List[str] = []
        self.backup_files: List[str] = []
    
    def read_csv_pdb_files(self) -> Set[str]:
        """從 CSV 檔案讀取 PDB 檔案名稱"""
        pdb_files = set()
        try:
            with open(self.csv_file, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                header = next(reader)
                
                pdb_column_idx = -1
                if 'PDB' in header:
                    pdb_column_idx = header.index('PDB')
                else:
                    pdb_column_idx = len(header) - 1
                
                for row in reader:
                    if len(row) > pdb_column_idx:
                        pdb_file = row[pdb_column_idx].strip()
                        if pdb_file.endswith('.pdb'):
                            pdb_files.add(pdb_file)
            
            self.csv_pdb_files = pdb_files
            print(f"✓ 從 CSV 讀取 {len(pdb_files)} 個 PDB 檔案")
            return pdb_files
        
        except Exception as e:
            print(f"✗ 讀取 CSV 檔案時出錯: {e}")
            return set()
    
    def read_directory_pdb_files(self) -> Set[str]:
        """從目錄讀取 PDB 檔案名稱"""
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
    
    def find_extra_files(self) -> Set[str]:
        """識別多餘的檔案"""
        self.extra_files = self.dir_pdb_files - self.csv_pdb_files
        print(f"✓ 找到 {len(self.extra_files)} 個多餘檔案")
        return self.extra_files
    
    def create_backup(self) -> bool:
        """建立多餘檔案的備份"""
        if not self.backup_dir:
            return False
        
        try:
            Path(self.backup_dir).mkdir(parents=True, exist_ok=True)
            
            for file in sorted(self.extra_files):
                src = os.path.join(self.pdb_dir, file)
                dst = os.path.join(self.backup_dir, file)
                
                if os.path.exists(src):
                    shutil.copy2(src, dst)
                    self.backup_files.append(file)
            
            print(f"✓ 已備份 {len(self.backup_files)} 個檔案到: {self.backup_dir}")
            return True
        
        except Exception as e:
            print(f"✗ 備份時出錯: {e}")
            return False
    
    def delete_extra_files(self, dry_run: bool = True) -> int:
        """
        刪除多餘的檔案
        
        Args:
            dry_run: 如果為 True，只顯示將要刪除的檔案，不真正刪除
        
        Returns:
            int: 刪除的檔案數
        """
        deleted_count = 0
        
        for file in sorted(self.extra_files):
            file_path = os.path.join(self.pdb_dir, file)
            
            if not os.path.exists(file_path):
                print(f"⚠️  檔案不存在: {file}")
                continue
            
            try:
                if dry_run:
                    file_size = os.path.getsize(file_path)
                    print(f"[模擬] 將刪除: {file} ({file_size / 1024:.1f} KB)")
                else:
                    os.remove(file_path)
                    self.deleted_files.append(file)
                    file_size = 0  # 已刪除，無法獲取大小
                    print(f"✓ 已刪除: {file}")
                
                deleted_count += 1
            
            except Exception as e:
                print(f"✗ 刪除 {file} 時出錯: {e}")
        
        return deleted_count
    
    def print_summary(self, dry_run: bool = True) -> None:
        """打印摘要"""
        print("\n" + "="*70)
        print("多餘檔案刪除摘要".center(70))
        print("="*70 + "\n")
        
        print(f"📊 統計:")
        print(f"  • CSV 中的檔案:     {len(self.csv_pdb_files):>3} 個")
        print(f"  • 目錄中的檔案:     {len(self.dir_pdb_files):>3} 個")
        print(f"  • 多餘的檔案:       {len(self.extra_files):>3} 個")
        print(f"  • 已刪除:           {len(self.deleted_files):>3} 個")
        print(f"  • 已備份:           {len(self.backup_files):>3} 個")
        
        print(f"\n🔍 多餘的檔案清單:")
        for file in sorted(self.extra_files):
            file_path = os.path.join(self.pdb_dir, file)
            if os.path.exists(file_path):
                size = os.path.getsize(file_path) / 1024
                status = "✓ 已刪除" if file in self.deleted_files else "待刪除"
                backup_status = " (已備份)" if file in self.backup_files else ""
                print(f"  • {file:30s} {size:>8.1f} KB  [{status}]{backup_status}")
            else:
                print(f"  • {file:30s}  不存在")
        
        mode = "模擬模式" if dry_run else "真實刪除"
        print(f"\n📌 執行模式: {mode}")
        print("="*70 + "\n")
    
    def save_log(self, output_file: str) -> None:
        """保存操作日誌"""
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write("="*70 + "\n")
                f.write("多餘 PDB 檔案刪除日誌\n".center(70))
                f.write("="*70 + "\n\n")
                
                f.write(f"執行時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                f.write(f"統計:\n")
                f.write(f"  • CSV 中的檔案:     {len(self.csv_pdb_files):>3} 個\n")
                f.write(f"  • 目錄中的檔案:     {len(self.dir_pdb_files):>3} 個\n")
                f.write(f"  • 多餘的檔案:       {len(self.extra_files):>3} 個\n")
                f.write(f"  • 已刪除:           {len(self.deleted_files):>3} 個\n")
                f.write(f"  • 已備份:           {len(self.backup_files):>3} 個\n\n")
                
                if self.deleted_files:
                    f.write(f"已刪除的檔案:\n")
                    for file in sorted(self.deleted_files):
                        f.write(f"  • {file}\n")
                
                if self.extra_files - set(self.deleted_files):
                    f.write(f"\n未刪除的檔案:\n")
                    for file in sorted(self.extra_files - set(self.deleted_files)):
                        f.write(f"  • {file}\n")
                
                f.write("\n" + "="*70 + "\n")
            
            print(f"✓ 日誌已保存到: {output_file}")
        except Exception as e:
            print(f"✗ 保存日誌時出錯: {e}")


def main():
    """主函數"""
    import sys
    
    project_root = Path(__file__).resolve().parents[2]
    csv_file = project_root / "01_raw_data/finetune" / "all.csv"
    pdb_dir = project_root / "01_raw_data/finetune" / "pdb_structures"
    backup_dir = project_root / "01_raw_data/finetune" / "pdb_structures_backup"
    
    # 建立刪除器實例
    deleter = ExtraFilesDeleter(str(csv_file), str(pdb_dir), str(backup_dir))
    
    print("=" * 70)
    print("開始識別和刪除多餘的 PDB 檔案...".center(70))
    print("=" * 70 + "\n")
    
    # 讀取檔案清單
    deleter.read_csv_pdb_files()
    deleter.read_directory_pdb_files()
    deleter.find_extra_files()
    
    if not deleter.extra_files:
        print("\n✅ 沒有多餘的檔案，無需刪除！")
        return
    
    # 先進行備份
    print("\n備份多餘檔案...")
    deleter.create_backup()
    
    # 進行乾運行（模擬）
    print("\n[1/2] 執行模擬刪除（dry run）...")
    deleter.delete_extra_files(dry_run=True)
    deleter.print_summary(dry_run=True)
    
    # 詢問用戶確認
    print("\n⚠️  確認真正刪除這些檔案?")
    print("多餘檔案已備份到:", backup_dir)
    response = input("請輸入 'YES' 確認刪除，或按 Enter 取消: ").strip().upper()
    
    if response == "YES":
        # 執行真正的刪除
        print("\n[2/2] 執行真正刪除...")
        deleter.deleted_files = []  # 重置已刪除清單
        deleter.delete_extra_files(dry_run=False)
        deleter.print_summary(dry_run=False)
        
        # 保存日誌
        log_file = project_root / "reports" / f"delete_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        deleter.save_log(str(log_file))
        
        print("\n✅ 刪除完成！")
    else:
        print("\n⏸️  已取消刪除操作。")


if __name__ == "__main__":
    main()
