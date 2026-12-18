"""
05_integrate_esm2.py - ESM-2 Integration with Chain-Aware Mapping

核心修正:
1. ESM-2 embeddings 從 minimized_proteins 生成，包含所有 chains
2. 建立 chain-specific residue index 映射
3. 使用 (chain_id, residue_number) 作為映射鍵
4. 回退策略：直接用序列位置對齊

關鍵觀察:
- minimized_proteins: 所有 chains 連接成一個序列
- interface_fragments: 只包含特定 chains 的界面區域
- ESM-2 embedding index = 按 chain 順序的累積 residue index
"""

import os
import argparse
import logging
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from Bio.PDB import PDBParser, MMCIFParser
from Bio.SeqUtils import seq1
import warnings
from collections import defaultdict

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

STANDARD_AA = set('ACDEFGHIKLMNPQRSTVWY')
TARGET_ESM_DIM = 640


def extract_chain_residues(pdb_file):
    """
    Extract residues from PDB/CIF with chain and position information.
    Returns: dict[chain_id] -> list of residue dicts, each with:
        - resnum: residue number
        - aa: single letter amino acid
        - atoms: list of atoms
        - seq_idx: position in concatenated sequence (for ESM-2 indexing)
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
    
    return chain_data, seq_idx  # Also return total sequence length


def build_chain_lookup(chain_data):
    """
    Build lookup table: (chain_id, resnum) -> seq_idx for ESM-2 indexing.
    """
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
        
        if output_file.exists():
            return {'status': 'skipped', 'stem': stem}
        
        parts = stem.split('_')
        pdb_id = parts[0]
        
        # Load existing graph data
        graph_data = torch.load(graph_file)
        physical_features = graph_data['x']
        positions = graph_data['pos']
        
        # Check for DNA backbone features
        dna_backbone_pos = graph_data.get('dna_backbone_pos')
        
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
            esm2_data = torch.load(esm2_file)
            esm2_emb = standardize_esm_dim(esm2_data['embedding'], TARGET_ESM_DIM)
            esm2_seq_len = esm2_emb.shape[0]
            
            # Step 2: Load minimized protein to build chain lookup
            # Try different file naming conventions: CIF and PDB, with/without _minimized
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
                if debug_mode:
                    logger.warning(f"{stem}: No minimized protein file")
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
                        if debug_mode:
                            logger.warning(f"{stem}: No interface PDB")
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
                                        if debug_mode:
                                            logger.debug(f"  Missing: chain={chain_id}, resnum={res['resnum']}")
                                    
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
                                
                                # Log low coverage cases for debugging
                                if debug_mode and coverage < 0.9:
                                    logger.info(f"{stem}: {mapped_count}/{total_residues} mapped ({coverage:.1%})")
                                    logger.info(f"  Interface chains: {list(interface_chain_data.keys())}")
                                    logger.info(f"  Full protein chains: {list(full_chain_data.keys())}")
        
        # Combine features
        combined_features = torch.cat([physical_features, esm2_features], dim=-1)
        
        integrated_data = {
            'x': combined_features,
            'pos': positions,
            'physical_dim': physical_dim,
            'esm2_dim': TARGET_ESM_DIM,
            'pdb_id': pdb_id,
            'mapping_status': mapping_status
        }
        
        if dna_backbone_pos is not None:
            integrated_data['dna_backbone_pos'] = dna_backbone_pos
        
        torch.save(integrated_data, output_file)
        
        return {
            'status': 'success',
            'stem': stem,
            'mapping_status': mapping_status
        }
        
    except Exception as e:
        if debug_mode:
            import traceback
            logger.error(f"Error {stem}: {traceback.format_exc()}")
        return {'status': 'error', 'stem': stem if 'stem' in locals() else 'unknown', 'error': str(e)}


def main():
    parser = argparse.ArgumentParser(description='Integrate ESM-2 with chain-aware mapping')
    parser.add_argument('--graph_dir', default='03_training_data/pretrain/graphs')
    parser.add_argument('--interface_dir', default='03_training_data/pretrain/interface_fragments')
    parser.add_argument('--minimized_dir', default='03_training_data/pretrain/minimized_proteins')
    parser.add_argument('--esm2_dir', default='03_training_data/pretrain/esm2')
    parser.add_argument('--output_dir', default='03_training_data/pretrain/final_graphs')
    parser.add_argument('--debug', action='store_true')
    
    args = parser.parse_args()
    
    if args.debug:
        logger.setLevel(logging.DEBUG)
    
    graph_path = Path(args.graph_dir)
    interface_path = Path(args.interface_dir)
    minimized_path = Path(args.minimized_dir)
    esm2_path = Path(args.esm2_dir)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Validate directories
    if not minimized_path.exists():
        logger.error(f"Minimized proteins dir not found: {minimized_path}")
        return
    
    graph_files = list(graph_path.glob('*.pt'))
    logger.info(f"Found {len(graph_files)} graph files")
    logger.info(f"Minimized proteins: {len(list(minimized_path.glob('*.pdb')))}")
    logger.info(f"ESM-2 embeddings: {len(list(esm2_path.glob('*_esm2.pt')))}")
    
    # Process
    stats = defaultdict(int)
    
    pbar = tqdm(graph_files, desc="Integrating ESM-2")
    
    for graph_file in pbar:
        result = process_single_fragment(
            (graph_file, interface_path, minimized_path, esm2_path, output_path, args.debug)
        )
        
        status = result.get('status')
        mapping_status = result.get('mapping_status', 'unknown')
        
        stats[status] += 1
        if status == 'success':
            stats[mapping_status] += 1
        
        pbar.set_postfix_str(mapping_status[:20])
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("INTEGRATION SUMMARY")
    logger.info("="*60)
    logger.info(f"Total graphs: {len(graph_files)}")
    logger.info(f"Success: {stats['success']}")
    logger.info(f"Skipped: {stats['skipped']}")
    logger.info(f"Errors: {stats['error']}")
    logger.info("\nMapping quality breakdown:")
    for key in sorted([k for k in stats.keys() if k.startswith('success_')], reverse=True):
        logger.info(f"  {key}: {stats[key]}")
    for key in sorted([k for k in stats.keys() if k not in ['success', 'skipped', 'error'] and not k.startswith('success_')]):
        logger.info(f"  {key}: {stats[key]}")
    logger.info("="*60)


if __name__ == '__main__':
    main()