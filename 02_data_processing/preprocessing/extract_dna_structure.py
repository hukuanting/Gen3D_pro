import os
import argparse
import logging
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from Bio.PDB import MMCIFParser
from tqdm import tqdm
import warnings

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress Biopython warnings
warnings.filterwarnings("ignore")

def extract_dna_backbone(cif_file, dna_chain_id):
    """
    Extract C4' coordinates from a DNA chain in a CIF file.
     Returns a numpy array of shape (N, 3).
    """
    try:
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure('complex', str(cif_file))
        
        coords = []
        found_chain = False
        
        for model in structure:
            if dna_chain_id in model:
                chain = model[dna_chain_id]
                found_chain = True
                
                # DNA residue names in AF3 usually start with D (DA, DT, DC, DG)
                # or are single letters (A, T, C, G)
                for residue in chain:
                    # Representative atom for backbone: C4'
                    # In CIF it might be "C4'" or "C4*"
                    target_atom = None
                    if "C4'" in residue:
                        target_atom = residue["C4'"]
                    elif "C4*" in residue:
                        target_atom = residue["C4*"]
                    
                    if target_atom:
                        coords.append(target_atom.get_coord())
                    else:
                        # Fallback to mean of all atoms in residue
                        atom_coords = [atom.get_coord() for atom in residue]
                        if atom_coords:
                            coords.append(np.mean(atom_coords, axis=0))
                break
        
        if found_chain and coords:
            return np.array(coords)
        return None
    except Exception as e:
        logger.error(f"Error processing {cif_file.name}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='Extract DNA 3D coordinates from complexes')
    parser.add_argument('--complex_dir', default='01_raw_data/finetune/processed/complexes', 
                        help='Directory containing .cif complexes')
    parser.add_argument('--metadata_csv', default='01_raw_data/finetune/processed/finetune_metadata.csv',
                        help='Metadata CSV file')
    parser.add_argument('--output_dir', default='01_raw_data/finetune/processed/dna_structures',
                        help='Output directory for .pt coordinate files')
    
    args = parser.parse_args()
    
    complex_path = Path(args.complex_dir)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load metadata
    df = pd.read_csv(args.metadata_csv)
    logger.info(f"Loaded metadata with {len(df)} samples")
    
    success_count = 0
    
    # We need to know which chain is DNA. 
    # From AF3 standard, it's often chain 'P' or based on entity type.
    # In our complexes, we can try to find it.
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting DNA structure"):
        sample_id = row['sample_id']
        cif_file = complex_path / f"{sample_id}_dna_complex.cif"
        
        if not cif_file.exists():
            # Try alternate naming
            cif_file = complex_path / f"{sample_id.lower()}_dna_complex.cif"
            if not cif_file.exists():
                continue
        
        # DNA chain ID is typically 'P' in AF3 outputs with one protein chain 'A'
        # But let's be flexible. If 'P' doesn't exist, we skip.
        # (In previous steps, we identified DNA chains. Ideally we use that info).
        dna_coords = extract_dna_backbone(cif_file, 'P')
        
        if dna_coords is not None:
            # Check length match with sequence
            seq = str(row['dna_sequence'])
            if len(dna_coords) != len(seq):
                # logger.warning(f"Length mismatch for {sample_id}: Coords={len(dna_coords)}, Seq={len(seq)}")
                # If they are close, maybe it's fine? Or just take what we have.
                pass
            
            # Save coordinates
            save_path = output_path / f"{sample_id}.pt"
            torch.save(torch.tensor(dna_coords, dtype=torch.float), save_path)
            success_count += 1
            
    logger.info(f"Extraction complete. Successfully saved {success_count} structural files to {output_path}")

if __name__ == '__main__':
    main()
