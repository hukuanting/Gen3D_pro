"""
recover_features.py - Recover missing geometric features

This script identifies interface fragments that don't have corresponding graph files
and retries the feature extraction process for them.
"""

import os
import argparse
import logging
import sys
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import process function from 04_features
try:
    from features_04 import process_single_file
except ImportError:
    # Try local import if running from same dir
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("features_04", Path(__file__).parent / "04_features.py")
        features_04 = importlib.util.module_from_spec(spec)
        sys.modules["features_04"] = features_04
        spec.loader.exec_module(features_04)
        process_single_file = features_04.process_single_file
    except Exception as e:
        logger.error(f"Failed to import 04_features.py: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description='Recover missing geometric features')
    parser.add_argument('--input_dir', default='03_training_data/pretrain/interface_fragments')
    parser.add_argument('--output_dir', default='03_training_data/pretrain')
    parser.add_argument('--apbs_exe', default='apbs', help='Path to APBS executable')
    parser.add_argument('--workers', type=int, default=8, help='Number of parallel workers')
    
    args = parser.parse_args()
    
    input_path = Path(args.input_dir)
    output_path = Path(args.output_dir)
    graphs_dir = output_path / 'graphs'
    
    # 1. Scan for missing files
    logger.info("Scanning for missing graphs...")
    interface_files = list(input_path.glob('*_interface.pdb'))
    graph_files = list(graphs_dir.glob('*.pt'))
    
    existing_stems = set(f.stem for f in graph_files)
    
    missing_files = []
    for f in interface_files:
        stem = f.stem.replace('_interface', '')
        if stem not in existing_stems:
            missing_files.append(f)
            
    logger.info(f"Total interfaces: {len(interface_files)}")
    logger.info(f"Existing graphs: {len(graph_files)}")
    logger.info(f"Missing graphs: {len(missing_files)}")
    
    if not missing_files:
        logger.info("No missing files to recover!")
        return

    logger.info(f"Attempting to recover {len(missing_files)} files...")
    
    # Prepare task arguments
    # process_single_file(args) -> f, output_path, apbs_exe, input_path
    task_args = [(f, output_path, args.apbs_exe, input_path) for f in missing_files]
    
    success_count = 0
    error_count = 0
    
    # Use multiprocessing
    with Pool(args.workers) as pool:
        for result in tqdm(pool.imap_unordered(process_single_file, task_args), 
                          total=len(missing_files), 
                          desc="Recovering"):
            if result is None:
                success_count += 1
            else:
                error_count += 1
                if error_count <= 10:
                    logger.warning(f"Failed: {result}")
                
    logger.info(f"Recovery complete. Recovered: {success_count}, Still Failed: {error_count}")

if __name__ == '__main__':
    main()
