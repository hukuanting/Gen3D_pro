import os
import sys
import argparse
import logging
import multiprocessing
import pickle
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm
import warnings
import csv
from collections import defaultdict
from Bio.PDB import PDBParser, MMCIFParser, PDBIO, Select, NeighborSearch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.archive.reader import find_structure, parse_structure

# Add scripts directory to path for pocket detection
sys.path.append(str(Path(__file__).parent.parent.parent / '02_data_processing/feature_extraction'))

try:
    from calculate_pocket import detect_pockets
except ImportError:
    logger.warning("Could not import pocket detection module")
    detect_pockets = None

# Suppress Biopython warnings
warnings.filterwarnings("ignore")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class InterfaceSelect(Select):
    def __init__(self, interface_residues):
        self.interface_residues = interface_residues # Set of (chain_id, res_id)

    def accept_residue(self, residue):
        # Check if residue is in the interface set
        chain_id = residue.get_parent().id
        res_id = residue.id
        return (chain_id, res_id) in self.interface_residues

class ChainSelect(Select):
    def __init__(self, chain_id):
        self.chain_id = chain_id

    def accept_chain(self, chain):
        return chain.id == self.chain_id

def get_interface_residues(structure, dna_chain_id, cutoff=10.0):
    """Identify protein residues within cutoff of a SPECIFIC DNA chain."""
    dna_atoms = []
    protein_atoms = []
    
    # Standard DNA residue names (just for safety, though we rely on chain_id)
    dna_resnames = {'DA', 'DT', 'DC', 'DG', 'DI', 'A', 'T', 'C', 'G', 'U'}
    
    for model in structure:
        for chain in model:
            # If this is the target DNA chain, collect its atoms
            if chain.id == dna_chain_id:
                for residue in chain:
                    for atom in residue:
                        dna_atoms.append(atom)
            else:
                # Potential protein chain
                # We collect all other atoms as potential protein candidates
                # We can filter by residue name if we want to be strict, but
                # 01_clean.py removed non-protein from the minimized structure anyway.
                # Here we are looking at RAW structure.
                # Let's assume anything NOT the target DNA chain is potential protein/ligand.
                # Better: Check if it looks like protein?
                # For robustness, let's just take everything else.
                for residue in chain:
                    resname = residue.get_resname().strip().upper()
                    # Skip if it looks like DNA/RNA
                    if resname in dna_resnames or (len(resname) == 2 and resname[0] == 'D' and resname[1] in 'ATCG'):
                        continue
                    
                    for atom in residue:
                        protein_atoms.append(atom)
                        
    if not dna_atoms or not protein_atoms:
        return set()
        
    # Build KDTree for PROTEIN atoms
    ns = NeighborSearch(protein_atoms)
    
    interface_residues = set()
    
    # Query with DNA atoms
    for atom in dna_atoms:
        center = atom.get_coord()
        neighbors = ns.search(center, cutoff, level='R')
        
        for residue in neighbors:
            chain_id = residue.get_parent().id
            res_id = residue.id
            interface_residues.add((chain_id, res_id))
            
    return interface_residues

def detect_pockets_on_full_protein(minimized_file, pocket_output_dir):
    """Run fpocket on full minimized protein and return set of pocket atom serial numbers."""
    if detect_pockets is None:
        return set()
    
    try:
        minimized_path = Path(minimized_file)
        
        # fpocket only supports PDB format, convert CIF if needed
        if minimized_path.suffix == '.cif':
            # Convert to temporary PDB
            from Bio.PDB import MMCIFParser, PDBIO
            parser = MMCIFParser(QUIET=True)
            structure = parser.get_structure('temp', str(minimized_path))
            
            # Check if structure exceeds PDB format limits BEFORE attempting conversion
            # PDB limits: single-char chain IDs, atom serial < 100000
            num_atoms = len(list(structure.get_atoms()))
            chain_ids = [chain.id for chain in structure.get_chains()]
            
            # Check for violations
            has_long_chain_ids = any(len(str(cid)) > 1 for cid in chain_ids)
            has_too_many_atoms = num_atoms >= 99999
            
            if has_long_chain_ids or has_too_many_atoms:
                logger.warning(
                    f"Structure {minimized_path.name} exceeds PDB format limits "
                    f"(chains: {has_long_chain_ids}, atoms: {num_atoms}). "
                    f"Skipping pocket detection."
                )
                return set()  # Return empty pocket set for large structures
            
            temp_pdb = pocket_output_dir / f"{minimized_path.stem}_temp.pdb"
            io = PDBIO()
            io.set_structure(structure)
            io.save(str(temp_pdb))
            
            fpocket_input = temp_pdb
        else:
            fpocket_input = minimized_path
            temp_pdb = None
        
        # Run fpocket
        detect_pockets(fpocket_input, pocket_output_dir)
        
        # Parse fpocket output to get pocket atoms
        pocket_atoms = parse_pocket_atoms(fpocket_input, pocket_output_dir)
        
        # Clean up temp file
        if temp_pdb and temp_pdb.exists():
            try:
                os.remove(temp_pdb)
            except:
                pass
        
        return pocket_atoms
        
    except Exception as e:
        logger.warning(f"Pocket detection failed for {minimized_file}: {e}")
        return set()

def parse_pocket_atoms(minimized_file, pocket_output_dir):
    """Parse fpocket output to extract atom serial numbers in pockets."""
    pocket_atoms = set()
    
    # fpocket creates output like: {basename}_out/{basename}_pocket*_atm.pdb
    basename = Path(minimized_file).stem
    fpocket_dir = pocket_output_dir / f"{basename}_out"
    
    if not fpocket_dir.exists():
        return set()
    
    # Find all pocket atom files
    pocket_files = list(fpocket_dir.glob(f"{basename}_pocket*_atm.pdb"))
    
    for pocket_file in pocket_files:
        try:
            parser = PDBParser(QUIET=True)
            structure = parser.get_structure('pocket', str(pocket_file))
            
            # Extract all atom serial numbers
            for atom in structure.get_atoms():
                pocket_atoms.add(atom.get_serial_number())
                
        except Exception as e:
            logger.warning(f"Failed to parse {pocket_file}: {e}")
            
    return pocket_atoms

def extract_interface(args):
    pdb_id, dna_chains, raw_file, minimized_file, output_dir, cutoff, pocket_temp_dir = args
    raw_path = Path(raw_file)
    minimized_path = Path(minimized_file)
    
    # Pocket output directory for fragments
    pocket_dir = output_dir / 'pockets'
    pocket_dir.mkdir(parents=True, exist_ok=True)
    
    # EARLY EXIT: Check if ALL outputs already exist for this PDB
    # This avoids expensive fpocket and parsing operations
    all_outputs_exist = True
    for dna_chain_id in dna_chains:
        output_file = output_dir / f"{pdb_id}_{dna_chain_id}_interface.pdb"
        pocket_file = pocket_dir / f"{pdb_id}_{dna_chain_id}_pocket_atoms.pkl"
        if not (output_file.exists() and pocket_file.exists()):
            all_outputs_exist = False
            break
    
    if all_outputs_exist:
        return None  # All done, skip this PDB entirely
    
    try:
        # 1. Parse Raw File ONCE
        raw_structure = parse_structure(raw_path, 'raw')
        
        # 2. Parse Minimized File ONCE
        if minimized_path.suffix == '.cif':
            min_parser = MMCIFParser(QUIET=True)
        else:
            min_parser = PDBParser(QUIET=True)
        min_structure = min_parser.get_structure('min', minimized_path)
        
        # 3. Detect pockets on FULL minimized protein (once per PDB)
        pocket_atoms_full = detect_pockets_on_full_protein(minimized_path, pocket_temp_dir)
        
        results = []
        
        # 4. Process each DNA chain
        for dna_chain_id in dna_chains:
            output_file = output_dir / f"{pdb_id}_{dna_chain_id}_interface.pdb"
            pocket_file = pocket_dir / f"{pdb_id}_{dna_chain_id}_pocket_atoms.pkl"
            dna_output_file = output_dir / f"{pdb_id}_{dna_chain_id}_dna.pdb"
            
            if output_file.exists() and pocket_file.exists() and dna_output_file.exists():
                continue
                
            # Find interface residues for THIS DNA chain
            interface_set = get_interface_residues(raw_structure, dna_chain_id, cutoff)
            
            if not interface_set:
                results.append(f"No interface for {pdb_id} chain {dna_chain_id}")
                continue
                
            # Extract from Minimized
            io = PDBIO()
            io.set_structure(min_structure)
            io.save(str(output_file), InterfaceSelect(interface_set))

            # Save DNA chain from Raw Structure
            io_dna = PDBIO()
            io_dna.set_structure(raw_structure)
            io_dna.save(str(dna_output_file), ChainSelect(dna_chain_id))
            
            # 5. Map pocket atoms to this interface fragment
            # Parse the saved interface fragment to get its atom serial numbers
            interface_parser = PDBParser(QUIET=True)
            interface_structure = interface_parser.get_structure('interface', str(output_file))
            
            # Find which interface atoms are in pockets
            pocket_atoms_for_fragment = set()
            for atom in interface_structure.get_atoms():
                serial = atom.get_serial_number()
                if serial in pocket_atoms_full:
                    pocket_atoms_for_fragment.add(serial)
            
            # Save pocket mapping for this fragment
            with open(pocket_file, 'wb') as f:
                pickle.dump(pocket_atoms_for_fragment, f)
            
        return None if not results else "; ".join(results)

    except Exception as e:
        return f"Error {pdb_id}: {e}"

def main():
    parser = argparse.ArgumentParser(description='03_interface: Extract interface from minimized proteins')
    parser.add_argument('--raw_dir', required=True, help='Directory containing raw PDB/CIF files')
    parser.add_argument('--minimized_dir', required=True, help='Directory containing _minimized.pdb files')
    parser.add_argument('--dna_csv', required=True, help='Path to dna_sequences.csv')
    parser.add_argument('--output_dir', required=True, help='Output directory for interface fragments')
    parser.add_argument('--cutoff', type=float, default=10.0, help='Interface cutoff distance')
    parser.add_argument('--workers', type=int, default=multiprocessing.cpu_count(), help='Number of workers')
    
    args = parser.parse_args()
    
    raw_path = Path(args.raw_dir)
    min_path = Path(args.minimized_dir)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 1. Read DNA CSV to get mapping: PDB_ID -> [Chain_ID, Chain_ID...]
    pdb_to_dna = defaultdict(list)
    with open(args.dna_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            pdb_id = row['pdb_id']
            chain_id = row['chain_id']
            pdb_to_dna[pdb_id].append(chain_id)
            
    logger.info(f"Loaded DNA chains for {len(pdb_to_dna)} PDBs")

    # 2. Create temporary pocket detection directory
    pocket_temp_dir = output_path / 'pocket_temp'
    pocket_temp_dir.mkdir(parents=True, exist_ok=True)
    
    # 3. Prepare tasks
    task_args = []
    for pdb_id, dna_chains in pdb_to_dna.items():
        # Find files
        # Raw
        raw_file = find_structure(raw_path, pdb_id)
        
        # Minimized
        min_pdb = min_path / f"{pdb_id}_minimized.pdb"
        min_cif = min_path / f"{pdb_id}_minimized.cif"
        min_file = min_pdb if min_pdb.exists() else (min_cif if min_cif.exists() else None)
        
        if raw_file and min_file:
            task_args.append((pdb_id, dna_chains, raw_file, min_file, output_path, args.cutoff, pocket_temp_dir))
        else:
            # logger.warning(f"Missing files for {pdb_id}")
            pass
            
    logger.info(f"Found {len(task_args)} valid PDBs to process")
    
    success_count = 0
    error_count = 0
    
    with Pool(args.workers) as pool:
        for result in tqdm(pool.imap_unordered(extract_interface, task_args), total=len(task_args)):
            if result is None:
                success_count += 1
            else:
                # If result is a string, it might be a warning or error
                if "Error" in result:
                    error_count += 1
                    logger.warning(result)
                else:
                    # Just warnings about no interface found
                    pass
                 
    logger.info(f"Interface extraction complete.")

if __name__ == '__main__':
    main()
