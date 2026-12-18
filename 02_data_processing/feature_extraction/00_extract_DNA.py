import sys
import argparse
import logging
import csv
from pathlib import Path
from Bio.SeqUtils import seq1
import warnings
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.archive.config import load_config
from scripts.archive.reader import iter_structure_files, parse_structure, structure_id

# Suppress Biopython warnings
warnings.filterwarnings("ignore")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def get_dna_sequence(chain):
    """Extract sequence from a DNA chain."""
    # Standard DNA residue names
    dna_residues = {'DA', 'DT', 'DC', 'DG', 'DI', 'A', 'T', 'C', 'G', 'U'}
    
    seq = []
    is_dna = False
    
    for residue in chain:
        # Remove whitespace and check if it's a standard nucleic acid
        resname = residue.get_resname().strip()
        
        # Simple heuristic: if it contains DNA residues, treat as DNA
        # PDB format often uses DA, DT, DC, DG
        # CIF might use A, T, C, G with specific entity types, but here we look at resnames
        if resname in dna_residues:
            # Map to 1-letter code
            # DA->A, DT->T, etc.
            if len(resname) == 2 and resname[0] == 'D':
                seq.append(resname[1])
            else:
                seq.append(resname)
            is_dna = True
    
    if is_dna and len(seq) > 0:
        return "".join(seq)
    return None

def process_file(file_path):
    """Process a single PDB/CIF file and extract DNA sequences."""
    try:
        pdb_id = structure_id(file_path)
        structure = parse_structure(file_path, pdb_id)
        
        results = []
        
        # Iterate over all models (usually just one)
        for model in structure:
            for chain in model:
                seq = get_dna_sequence(chain)
                if seq:
                    # Found a DNA chain
                    results.append({
                        'pdb_id': pdb_id,
                        'chain_id': chain.id,
                        'sequence': seq,
                        'length': len(seq),
                        'file_path': str(file_path)
                    })
        return results
        
    except Exception as e:
        logger.error(f"Error processing {file_path.name}: {e}")
        return []

def main():
    parser = argparse.ArgumentParser(description='00_extract_DNA: Extract DNA sequences from raw files')
    parser.add_argument('--input_dir', required=True, help='Raw PDB/CIF directory or dataset name from configs/archive.toml')
    parser.add_argument('--output_csv', required=True, help='Output CSV file path')
    
    args = parser.parse_args()
    
    input_path = load_config().pipeline_input('extract_dna', args.input_dir)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    
    files = iter_structure_files(input_path)
    logger.info(f"Found {len(files)} files in {input_path}")
    
    # Check if output already exists - skip if so
    if output_csv.exists():
        logger.info(f"Output CSV already exists: {output_csv}. Skipping extraction.")
        return
    
    all_dna_records = []
    
    for f in tqdm(files, desc="Extracting DNA"):
        records = process_file(f)
        all_dna_records.extend(records)
        
    # Write to CSV
    if all_dna_records:
        keys = all_dna_records[0].keys()
        with open(output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(all_dna_records)
        logger.info(f"Successfully extracted {len(all_dna_records)} DNA sequences to {output_csv}")
    else:
        logger.warning("No DNA sequences found!")

if __name__ == '__main__':
    main()
