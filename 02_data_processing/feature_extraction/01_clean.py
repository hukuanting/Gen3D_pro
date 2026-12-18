import os
import sys
import argparse
import logging
import multiprocessing
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm
import warnings
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.archive.reader import is_mmcif, iter_structure_files, parse_structure, structure_id

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    from pdbfixer import PDBFixer
    from openmm.app import PDBFile, PDBxFile
    from Bio.PDB import PDBIO, MMCIFIO, Select
    from Bio.PDB.Polypeptide import is_aa
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False
    logger.error("Required libraries (PDBFixer, OpenMM, Biopython) not installed.")

# Standard amino acids (3-letter codes)
PROTEIN_RESIDUES = {
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
    'HID', 'HIE', 'HIP', 'CYX', 'ASH', 'GLH', 'LYN', 'MSE' # MSE is often Selenomethionine, treat as protein
}

class ProteinSelect(Select):
    def accept_residue(self, residue):
        # Keep only standard amino acids
        return residue.get_resname().strip().upper() in PROTEIN_RESIDUES

def clean_full_protein(args):
    input_file, output_dir = args
    input_path = Path(input_file)
    
    # Determine output format based on input
    pdb_id = structure_id(input_path)
    is_cif = is_mmcif(input_path)
    output_ext = '.cif' if is_cif else '.pdb'
    output_file = output_dir / f"{pdb_id}_clean{output_ext}"
    
    if output_file.exists():
        return None
        
    if not HAS_DEPS:
        return "Dependencies missing"

    try:
        # Step 1: Pre-clean with Biopython
        # Goal: Remove non-protein atoms, fix NaNs, and save a clean temp file for PDBFixer
        
        try:
            structure = parse_structure(input_path, 'temp')
        except Exception as e:
            return f"Biopython parse error {input_path.name}: {e}"

        # Filter atoms and residues
        # We want to remove:
        # 1. Non-protein residues (Water, DNA, Ions)
        # 2. Atoms with NaN coordinates
        
        atoms_to_remove = []
        residues_to_remove = []
        chains_to_remove = []
        
        for model in structure:
            for chain in model:
                # Check if chain has any protein residues
                has_protein = False
                
                for residue in chain:
                    resname = residue.get_resname().strip().upper()
                    if resname in PROTEIN_RESIDUES:
                        has_protein = True
                        
                        # Check atoms in protein residue
                        for atom in residue:
                            # Check for NaN coords
                            coords = atom.get_coord()
                            if np.isnan(coords).any() or np.isinf(coords).any():
                                atoms_to_remove.append(atom)
                                continue
                                
                            # Ensure B-factor/Occupancy are valid numbers
                            if atom.bfactor is None or np.isnan(atom.bfactor):
                                atom.set_bfactor(0.0)
                            if atom.occupancy is None or np.isnan(atom.occupancy):
                                atom.set_occupancy(1.0)
                                
                    else:
                        # Mark non-protein residue for removal
                        residues_to_remove.append(residue)
                
                if not has_protein:
                    chains_to_remove.append(chain)

        # Apply removals
        for atom in atoms_to_remove:
            atom.get_parent().detach_child(atom.id)
            
        for residue in residues_to_remove:
            if residue.get_parent():
                residue.get_parent().detach_child(residue.id)
                
        for chain in chains_to_remove:
            if chain.get_parent():
                chain.get_parent().detach_child(chain.id)

        # Check if empty
        if len(list(structure.get_atoms())) == 0:
            return f"No protein atoms found in {input_path.name}"

        # Save intermediate file
        # Try PDB format first as it's most robust for PDBFixer
        # If too large, use CIF
        num_chains = len(list(structure.get_chains()))
        num_atoms = len(list(structure.get_atoms()))
        
        use_cif_temp = num_chains > 62 or num_atoms > 99999
        
        temp_file = output_dir / f"temp_{pdb_id}{'.cif' if use_cif_temp else '.pdb'}"
        
        try:
            if use_cif_temp:
                io = MMCIFIO()
                io.set_structure(structure)
                io.save(str(temp_file))
            else:
                io = PDBIO()
                io.set_structure(structure)
                io.save(str(temp_file))
        except Exception as e:
            # Fallback to CIF if PDB save failed (e.g. chain ID issues)
            temp_file = output_dir / f"temp_{pdb_id}.cif"
            try:
                io = MMCIFIO()
                io.set_structure(structure)
                io.save(str(temp_file))
            except Exception as e2:
                return f"Failed to save temp file for {input_path.name}: {e2}"

        # Step 2: Run PDBFixer on the pre-cleaned file
        try:
            # Just pass the filename, PDBFixer handles .cif automatically
            fixer = PDBFixer(filename=str(temp_file))
                
            # 1. Find Missing Residues
            fixer.findMissingResidues()
            
            # 2. Find and Replace Non-standard Residues
            fixer.findNonstandardResidues()
            fixer.replaceNonstandardResidues()
            
            # 3. Remove Heterogens
            fixer.removeHeterogens(keepWater=False)
            
            # 4. Find Missing Atoms
            fixer.findMissingAtoms()
            fixer.addMissingAtoms()
            
            # 5. Add Hydrogens (pH 7.0)
            fixer.addMissingHydrogens(7.0)
            
            # Save final output
            # Match input format if possible, but use CIF if large
            save_as_cif = is_cif or use_cif_temp
            
            with open(output_file, 'w') as f:
                if save_as_cif:
                    PDBxFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)
                else:
                    PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)
                    
        except Exception as e:
            return f"PDBFixer failed for {input_path.name}: {e}"
        finally:
            # Cleanup temp
            if temp_file.exists():
                try:
                    os.remove(temp_file)
                except:
                    pass

        return None

    except Exception as e:
        return f"Error {input_path.name}: {e}"

def main():
    parser = argparse.ArgumentParser(description='01_clean: Clean full protein structures')
    parser.add_argument('--input_dir', required=True, help='Directory containing raw PDB/CIF files')
    parser.add_argument('--output_dir', required=True, help='Output directory for cleaned proteins')
    parser.add_argument('--workers', type=int, default=multiprocessing.cpu_count(), help='Number of workers')
    
    args = parser.parse_args()
    
    input_path = Path(args.input_dir)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Collect files
    files = iter_structure_files(input_path)
    logger.info(f"Found {len(files)} files")
    
    task_args = [(f, output_path) for f in files]
    
    success_count = 0
    error_count = 0
    
    with Pool(args.workers) as pool:
        for result in tqdm(pool.imap_unordered(clean_full_protein, task_args), total=len(files)):
            if result is None:
                success_count += 1
            else:
                error_count += 1
                logger.warning(result)
                
    logger.info(f"Cleaning complete. Success: {success_count}, Errors: {error_count}")

if __name__ == '__main__':
    main()