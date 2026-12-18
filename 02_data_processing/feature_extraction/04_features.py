import os
import argparse
import logging
import torch
import numpy as np
import pickle
import multiprocessing
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm
from Bio.PDB import PDBParser
import warnings
import traceback
import sys

# Add project root to path to import existing modules
sys.path.append(str(Path(__file__).parent.parent.parent / '02_data_processing/feature_extraction'))

try:
    from calculate_electric import calculate_electrostatics
    from calculate_hydrophobicity import calculate_hydrophobicity
    from calculate_sas import run_freesasa
    from calculate_pocket import detect_pockets
    from calculate_hydrogenbond import identify_hbond_features, process_pqr_file
except ImportError as e:
    logging.error(f"Failed to import feature modules: {e}")
    # Mock for testing if modules missing
    calculate_electrostatics = None

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')

def get_atom_features(atom, residue, electric, hydro, sasa, is_in_pocket, is_donor, is_acceptor):
    """Construct feature vector for an atom."""
    # Atom Type
    atom_types = ['C', 'N', 'O', 'S']
    atom_type_vec = [1 if atom.element == t else 0 for t in atom_types]
    if sum(atom_type_vec) == 0:
        atom_type_vec.append(1) # Other
    else:
        atom_type_vec.append(0)
        
    # Residue Type
    aa_types = [
        'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
        'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR'
    ]
    resname = residue.get_resname().strip().upper()
    res_vec = [1 if resname == aa else 0 for aa in aa_types]
    if sum(res_vec) == 0:
        res_vec.append(1) # Other
    else:
        res_vec.append(0)
        
    features = atom_type_vec + res_vec + [electric, hydro, sasa, float(is_in_pocket), float(is_donor), float(is_acceptor)]
    return features

def pdb_to_graph(pdb_file, electric_pdb, hydro_pdb, sasa_pdb, pocket_pkl, hbond_pkl, dna_pdb_file=None):
    """Convert PDB and feature files to PyG Data object."""
    parser = PDBParser(QUIET=True)
    
    # Load structures
    struct_orig = parser.get_structure('orig', str(pdb_file))
    struct_elec = parser.get_structure('elec', str(electric_pdb))
    struct_hydro = parser.get_structure('hydro', str(hydro_pdb))
    struct_sasa = parser.get_structure('sasa', str(sasa_pdb))
    
    # Load DNA structure if available
    dna_coords = []
    if dna_pdb_file and dna_pdb_file.exists():
        try:
            struct_dna = parser.get_structure('dna', str(dna_pdb_file))
            # Extract C1' (or C1*) from each residue
            for model in struct_dna:
                for chain in model:
                    for residue in chain:
                        # Try to find C1' or C1*
                        c1 = None
                        if 'C1\'' in residue:
                            c1 = residue['C1\'']
                        elif 'C1*' in residue:
                            c1 = residue['C1*']
                        
                        if c1:
                            dna_coords.append(c1.get_coord())
                        else:
                            # Fallback: use first atom (often P or O5') if sugar is missing?
                            # Or skip? Better to skip or use center of mass.
                            # For now, let's try to get ANY atom to maintain sequence length if possible,
                            # but strictly C1' is better for backbone.
                            pass
        except Exception as e:
            logger.warning(f"Failed to load DNA structure from {dna_pdb_file}: {e}")

    # Load pocket atoms
    pocket_atoms_indices = set()
    if pocket_pkl.exists():
        with open(pocket_pkl, 'rb') as f:
            pocket_atoms_indices = pickle.load(f)

    # Load H-bond features
    donor_indices = set()
    acceptor_indices = set()
    if hbond_pkl.exists():
        with open(hbond_pkl, 'rb') as f:
            hbond_data = pickle.load(f)
            donor_indices = hbond_data.get('donors', set())
            acceptor_indices = hbond_data.get('acceptors', set())
        
    atoms_orig = list(struct_orig.get_atoms())
    atoms_elec = list(struct_elec.get_atoms())
    atoms_hydro = list(struct_hydro.get_atoms())
    atoms_sasa = list(struct_sasa.get_atoms())
    
    if not (len(atoms_orig) == len(atoms_elec) == len(atoms_hydro) == len(atoms_sasa)):
        logger.error(f"Atom count mismatch for {pdb_file}")
        return None
        
    node_features = []
    coords = []
    
    for i in range(len(atoms_orig)):
        atom = atoms_orig[i]
        res = atom.get_parent()
        
        # Get features from B-factors
        elec_val = atoms_elec[i].get_bfactor()
        hydro_val = atoms_hydro[i].get_bfactor()
        sasa_val = atoms_sasa[i].get_bfactor()
        
        # Pocket status
        atom_serial = atom.get_serial_number()
        is_pocket = atom_serial in pocket_atoms_indices
        
        # H-bond status
        is_donor = atom_serial in donor_indices
        is_acceptor = atom_serial in acceptor_indices
        
        feat = get_atom_features(atom, res, elec_val, hydro_val, sasa_val, is_pocket, is_donor, is_acceptor)
        node_features.append(feat)
        coords.append(atom.get_coord())
        
    x = torch.tensor(node_features, dtype=torch.float)
    pos = torch.tensor(np.array(coords), dtype=torch.float)
    
    data = {'x': x, 'pos': pos}
    
    if dna_coords:
        data['dna_backbone_pos'] = torch.tensor(np.array(dna_coords), dtype=torch.float)
        
    return data

def process_single_file(args):
    """Process a single interface file - for multiprocessing."""
    f, output_path, apbs_exe, input_path = args
    
    # Directories
    pqr_dir = output_path / 'intermediate' / 'pqr'
    elec_dir = output_path / 'intermediate' / 'electric'
    hydro_dir = output_path / 'intermediate' / 'hydro'
    sasa_dir = output_path / 'intermediate' / 'sasa'
    hbond_dir = output_path / 'intermediate' / 'hbond'
    graphs_dir = output_path / 'graphs'
    
    try:
        # Use full stem for intermediate files
        full_stem = f.stem
        output_stem = full_stem.replace('_interface', '')
        
        # Check if output graph already exists - skip if so
        output_graph = graphs_dir / f"{output_stem}.pt"
        if output_graph.exists():
            return None  # Success (already done)
        
        # 1. Electrostatics (Generates PQR)
        if calculate_electrostatics:
            if not calculate_electrostatics(f, pqr_dir, elec_dir, apbs_exe):
                return f"Electrostatics failed for {f.name}"
        else:
            return "Feature modules not loaded"
            
        electric_pdb = elec_dir / f"{full_stem}_electric.pdb"
        pqr_file = pqr_dir / f"{full_stem}.pqr"
        
        # 2. Hydrophobicity
        hydro_pdb = hydro_dir / f"{output_stem}_hydro.pdb"
        if not calculate_hydrophobicity(f, hydro_pdb):
            return f"Hydrophobicity failed for {f.name}"
            
        # 3. SASA
        sasa_pdb = sasa_dir / f"{output_stem}_sasa.pdb"
        run_freesasa(f, sasa_pdb)
        if not sasa_pdb.exists():
            return f"SASA failed for {f.name}"
            
        # 4. Pocket (Load pre-computed from step 03)
        pocket_pkl = input_path / 'pockets' / f"{output_stem}_pocket_atoms.pkl"
        if not pocket_pkl.exists():
            # Create empty pocket file as fallback
            pocket_pkl.parent.mkdir(parents=True, exist_ok=True)
            with open(pocket_pkl, 'wb') as pf:
                pickle.dump(set(), pf)
        
        # 5. Hydrogen Bond
        if pqr_file.exists() and process_pqr_file:
            process_pqr_file(pqr_file, hbond_dir)
        hbond_pkl = hbond_dir / f"{output_stem}_hbond.pkl"
        
        # DNA PDB File
        dna_pdb_file = input_path / f"{output_stem}_dna.pdb"

        # 6. Build Graph
        data = pdb_to_graph(f, electric_pdb, hydro_pdb, sasa_pdb, pocket_pkl, hbond_pkl, dna_pdb_file)
        
        if data is not None:
            torch.save(data, output_graph)
            return None  # Success
        else:
            return f"Graph building failed for {f.name}"
            
    except Exception as e:
        return f"Error processing {f.name}: {e}"

def main():
    parser = argparse.ArgumentParser(description='04_features: Extract features from interface fragments')
    parser.add_argument('--input_dir', required=True, help='Directory containing _interface.pdb files')
    parser.add_argument('--output_dir', required=True, help='Output directory for graphs')
    parser.add_argument('--apbs_exe', default='apbs', help='Path to APBS executable')
    parser.add_argument('--workers', type=int, default=4, help='Number of parallel workers')
    
    args = parser.parse_args()
    
    input_path = Path(args.input_dir)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Intermediate directories
    pqr_dir = output_path / 'intermediate' / 'pqr'
    elec_dir = output_path / 'intermediate' / 'electric'
    hydro_dir = output_path / 'intermediate' / 'hydro'
    sasa_dir = output_path / 'intermediate' / 'sasa'
    pocket_dir = output_path / 'intermediate' / 'pocket'
    hbond_dir = output_path / 'intermediate' / 'hbond'
    graphs_dir = output_path / 'graphs'
    
    for d in [pqr_dir, elec_dir, hydro_dir, sasa_dir, pocket_dir, hbond_dir, graphs_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    files = list(input_path.glob('*_interface.pdb'))
    logger.info(f"Found {len(files)} interface files")
    
    # Prepare task arguments
    task_args = [(f, output_path, args.apbs_exe, input_path) for f in files]
    
    success_count = 0
    error_count = 0
    
    # Use multiprocessing
    with Pool(args.workers) as pool:
        for result in tqdm(pool.imap_unordered(process_single_file, task_args), 
                          total=len(files), 
                          desc="Extracting Features"):
            if result is None:
                success_count += 1
            else:
                error_count += 1
                logger.warning(result)
                
    logger.info(f"Feature extraction complete. Success: {success_count}, Errors: {error_count}")

if __name__ == '__main__':
    main()
