"""
integrate_esm2_core.py - Core logic for ESM-2 Integration

Shared process function for both 05_integrate_esm2.py and smart_reintegrate_fast.py
"""

import torch
import logging
from pathlib import Path
from collections import defaultdict
from Bio.PDB import PDBParser, MMCIFParser
from Bio.SeqUtils import seq1

logger = logging.getLogger(__name__)

STANDARD_AA = set('ACDEFGHIKLMNPQRSTVWY')
TARGET_ESM_DIM = 640

def extract_chain_residues(pdb_file):
    """
    Extract residues from PDB/CIF with chain and position information.
    """
    file_path = Path(pdb_file)
    if file_path.suffix.lower() == '.cif':
        parser = MMCIFParser(QUIET=True)
    else:
        parser = PDBParser(QUIET=True)
    structure = parser.get_structure('protein', str(pdb_file))
    
    chain_data = defaultdict(list)
    seq_idx = 0  # Global sequence index across all chains
    
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.id[0] == ' ':  # Standard residue
                    resname = residue.get_resname().strip()
                    try:
                        aa = seq1(resname)
                        if aa in STANDARD_AA:
                            chain_data[chain.id].append({
                                'resnum': residue.id[1],
                                'icode': residue.id[2].strip(),
                                'aa': aa,
                                'atoms': list(residue.get_atoms()),
                                'seq_idx': seq_idx
                            })
                            seq_idx += 1
                    except:
                        pass
    return chain_data, seq_idx


def build_chain_lookup(chain_data):
    """Build lookup table: (chain_id, resnum) -> seq_idx for ESM-2 indexing."""
    lookup = {}
    for chain_id, residues in chain_data.items():
        for res in residues:
            key = (chain_id, res['resnum'])
            lookup[key] = res['seq_idx']
    return lookup


def standardize_esm_dim(embedding, target_dim=TARGET_ESM_DIM):
    """Standardize ESM-2 embedding dimension."""
    if embedding is None:
        return None
    current_dim = embedding.shape[-1]
    if current_dim == target_dim:
        return embedding
    elif current_dim > target_dim:
        return embedding[..., :target_dim]
    else:
        pad_size = target_dim - current_dim
        padding = torch.zeros(*embedding.shape[:-1], pad_size)
        return torch.cat([embedding, padding], dim=-1)


def process_single_fragment(args):
    """Process a single interface fragment with chain-aware ESM-2 mapping."""
    graph_file, interface_dir, minimized_dir, esm2_dir, output_dir, debug_mode = args
    
    try:
        graph_path = Path(graph_file)
        stem = graph_path.stem  # e.g., "1A36_B"
        output_file = output_dir / f"{stem}.pt"
        
        # Check if already exists (skip if so, caller should handle deletion if overwrite intended)
        if output_file.exists():
            return {'status': 'skipped', 'stem': stem}
        
        parts = stem.split('_')
        pdb_id = parts[0]
        
        # Load existing graph data
        graph_data = torch.load(graph_file)
        physical_features = graph_data['x']
        positions = graph_data['pos']
        num_atoms = physical_features.shape[0]
        physical_dim = physical_features.shape[1]
        
        # Default: zeros
        esm2_features = torch.zeros(num_atoms, TARGET_ESM_DIM)
        mapping_status = 'default_zeros'
        
        # Step 1: Load ESM-2 embedding
        esm2_file = esm2_dir / f"{pdb_id}_esm2.pt"
        if not esm2_file.exists():
            if debug_mode:
                logger.warning(f"{stem}: No ESM-2 file")
            mapping_status = 'no_esm2_file'
        else:
            try:
                esm2_data = torch.load(esm2_file)
                esm2_emb = standardize_esm_dim(esm2_data['embedding'], TARGET_ESM_DIM)
                
                # Check for NaN in ESM-2 embedding (Safety check)
                if torch.isnan(esm2_emb).any():
                   return {'status': 'error', 'stem': stem, 'error': 'NaN in source ESM-2 embedding'}

                esm2_seq_len = esm2_emb.shape[0]
                
                # Step 2: Load minimized protein to build chain lookup
                minimized_file = None
                for pattern in [
                    minimized_dir / f"{pdb_id}_minimized.cif",
                    minimized_dir / f"{pdb_id}_minimized.pdb",
                    minimized_dir / f"{pdb_id}.cif",
                    minimized_dir / f"{pdb_id}.pdb"
                ]:
                    if pattern.exists():
                        minimized_file = pattern
                        break
                
                if minimized_file is None:
                    mapping_status = 'no_minimized_file'
                else:
                    full_chain_data, full_seq_len = extract_chain_residues(minimized_file)
                    
                    if not full_chain_data:
                        mapping_status = 'no_residues_in_full'
                    else:
                        chain_lookup = build_chain_lookup(full_chain_data)
                        
                        # Step 3: Load interface fragment
                        interface_pdb = interface_dir / f"{stem}_interface.pdb"
                        if not interface_pdb.exists():
                            mapping_status = 'no_interface_pdb'
                        else:
                            interface_chain_data, _ = extract_chain_residues(interface_pdb)
                            
                            if not interface_chain_data:
                                mapping_status = 'no_interface_residues'
                            else:
                                # Step 4: Map interface residues to ESM-2 indices
                                esm2_features_list = []
                                mapped_count = 0
                                total_residues = 0
                                
                                # Process chains in sorted order
                                for chain_id in sorted(interface_chain_data.keys()):
                                    for res in interface_chain_data[chain_id]:
                                        total_residues += 1
                                        key = (chain_id, res['resnum'])
                                        esm_idx = chain_lookup.get(key)
                                        
                                        if esm_idx is not None and esm_idx < esm2_seq_len:
                                            res_esm = esm2_emb[esm_idx]
                                            mapped_count += 1
                                        else:
                                            res_esm = torch.zeros(TARGET_ESM_DIM)
                                        
                                        # All atoms in this residue get the same embedding
                                        for _ in res['atoms']:
                                            esm2_features_list.append(res_esm)
                                
                                # Pad or truncate to match expected atom count
                                while len(esm2_features_list) < num_atoms:
                                    esm2_features_list.append(torch.zeros(TARGET_ESM_DIM))
                                
                                esm2_features = torch.stack(esm2_features_list[:num_atoms])
                                
                                if total_residues > 0:
                                    coverage = mapped_count / total_residues
                                    mapping_status = f'success_{coverage:.0%}'
            except Exception as e:
                mapping_status = f'error_loading_esm: {str(e)}'
        
        # Combine features
        combined_features = torch.cat([physical_features, esm2_features], dim=-1)
        
        # Final NaN check
        if torch.isnan(combined_features).any():
             return {'status': 'error', 'stem': stem, 'error': 'NaN in final combined features'}

        integrated_data = {
            'x': combined_features,
            'pos': positions,
            'physical_dim': physical_dim,
            'esm2_dim': TARGET_ESM_DIM,
            'pdb_id': pdb_id,
            'mapping_status': mapping_status
        }
        
        torch.save(integrated_data, output_file)
        
        return {
            'status': 'success',
            'stem': stem,
            'mapping_status': mapping_status
        }
        
    except Exception as e:
        return {'status': 'error', 'stem': stem if 'stem' in locals() else 'unknown', 'error': str(e)}
