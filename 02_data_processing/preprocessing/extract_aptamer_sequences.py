
import os
import sys
import argparse
from pathlib import Path
from Bio.PDB.Polypeptide import is_aa
import warnings
from Bio import BiopythonWarning

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.archive.reader import iter_structure_files, parse_structure, structure_id

# Suppress Biopython warnings
warnings.simplefilter('ignore', BiopythonWarning)

def get_chain_type(chain):
    """
    Determine if a chain is Protein, Nucleic Acid, or Other.
    Returns: 'Protein', 'DNA', 'RNA', 'Hybrid', or 'Other'
    """
    nucleic_acids = {
        'A', 'C', 'G', 'T', 'U', 'DA', 'DC', 'DG', 'DT', 'DU',
        'ADE', 'CYT', 'GUA', 'THY', 'URA', '+A', '+C', '+G', '+T', '+U',
        'RA', 'RC', 'RG', 'RU'
    }
    
    total_residues = 0
    protein_residues = 0
    nucleic_residues = 0
    
    for residue in chain:
        # Skip water and hetatoms
        if residue.id[0] != ' ':
            continue
            
        resname = residue.resname.strip().upper()
        total_residues += 1
        
        if is_aa(residue, standard=True):
            protein_residues += 1
        elif resname in nucleic_acids:
            nucleic_residues += 1
            
    if total_residues == 0:
        return 'Empty'
        
    protein_ratio = protein_residues / total_residues
    nucleic_ratio = nucleic_residues / total_residues
    
    if protein_ratio > 0.8:
        return 'Protein'
    elif nucleic_ratio > 0.8:
        # Check if DNA or RNA (simple heuristic based on residue names)
        is_rna = False
        for residue in chain:
            if residue.id[0] == ' ':
                if 'U' in residue.resname.upper() or 'URA' in residue.resname.upper():
                    is_rna = True
                    break
        return 'RNA' if is_rna else 'DNA'
    elif protein_ratio > 0 and nucleic_ratio > 0:
        return 'Hybrid'
    else:
        return 'Other'

def extract_aptamer_sequences(pdb_dir, output_fasta):
    """
    Extracts nucleic acid sequences from PDB/CIF files.
    """
    output_dir = os.path.dirname(output_fasta)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Starting aptamer sequence extraction from: {pdb_dir}")
    
    structure_files = iter_structure_files(pdb_dir)
    
    count = 0
    failures = 0
    with open(output_fasta, 'w') as f_out:
        for filepath in structure_files:
            pdb_id = structure_id(filepath)
            
            try:
                structure = parse_structure(filepath, pdb_id)
                
                for model in structure:
                    for chain in model:
                        chain_type = get_chain_type(chain)
                        
                        if chain_type in ['DNA', 'RNA']:
                            sequence = []
                            for residue in chain:
                                if residue.id[0] != ' ':
                                    continue
                                resname = residue.resname.strip().upper()
                                # Simple mapping, can be improved
                                if 'A' in resname: base = 'A'
                                elif 'C' in resname: base = 'C'
                                elif 'G' in resname: base = 'G'
                                elif 'T' in resname: base = 'T'
                                elif 'U' in resname: base = 'U'
                                else: base = 'N'
                                sequence.append(base)
                            
                            if sequence:
                                header = f">{pdb_id}|{chain.id}|{chain_type}"
                                f_out.write(header + "\n")
                                f_out.write("".join(sequence) + "\n")
                                count += 1
                                
            except Exception as e:
                failures += 1
                print(f"Error processing {filepath.name}: {type(e).__name__}: {e}", file=sys.stderr)
                
    print(f"Extracted {count} aptamer sequences to {output_fasta}; {failures} files failed")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdb_dir', required=True, help='Directory containing raw PDB/CIF complexes')
    parser.add_argument('--output_fasta', required=True, help='Output FASTA file')
    args = parser.parse_args()
    
    extract_aptamer_sequences(args.pdb_dir, args.output_fasta)
