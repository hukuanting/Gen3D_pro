import os
import sys
import argparse
import logging
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import multiprocessing as mp
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.archive.reader import parse_structure

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress Biopython warnings
warnings.filterwarnings("ignore")

def extract_single(args):
    pdb_id, chain_id, cif_path, output_dir = args
    cif_path = Path(cif_path)
    output_path = Path(output_dir) / f"{pdb_id}_{chain_id}.pt"
    
    if output_path.exists():
        return True
        
    if not cif_path.exists():
        return False
        
    try:
        structure = parse_structure(cif_path, 'complex')
        
        coords = []
        for model in structure:
            if chain_id in model:
                chain = model[chain_id]
                for residue in chain:
                    target_atom = None
                    # Try common DNA backbone atoms
                    for atom_name in ["C4'", "C4*", "P"]:
                        if atom_name in residue:
                            target_atom = residue[atom_name]
                            break
                    
                    if target_atom:
                        coords.append(target_atom.get_coord())
                    else:
                        atom_coords = [atom.get_coord() for atom in residue]
                        if atom_coords:
                            coords.append(np.mean(atom_coords, axis=0))
                break
        
        if coords:
            torch.save(torch.tensor(np.array(coords), dtype=torch.float), output_path)
            return True
        return False
    except Exception:
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='03_training_data/pretrain/dna_sequences.csv')
    parser.add_argument('--output_dir', default='03_training_data/pretrain/dna_structures')
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    args = parser.parse_args()
    
    df = pd.read_csv(args.csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tasks = []
    for _, row in df.iterrows():
        tasks.append((row['pdb_id'], row['chain_id'], row['file_path'], args.output_dir))
        
    logger.info(f"Starting extraction for {len(tasks)} samples using {args.workers} workers...")
    
    with mp.Pool(args.workers) as pool:
        results = list(tqdm(pool.imap_unordered(extract_single, tasks), total=len(tasks)))
        
    success = sum(results)
    logger.info(f"Completed. Successfully extracted {success}/{len(tasks)} samples.")

if __name__ == '__main__':
    main()
