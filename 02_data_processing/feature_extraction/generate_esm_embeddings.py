"""
generate_esm_embeddings.py - ESM-2 特征提取（記憶體優化版）

從minimized蛋白質結構中提取ESM-2嵌入特征。
優化記憶體使用，防止系統崩潰。

輸入: 03_training_data/pretrain/minimized_proteins/*.{pdb,cif}
輸出: 03_training_data/pretrain/esm2/{pdb_id}_esm2.pt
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
import gc
import psutil
import time

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')

# Standard amino acids for validation
STANDARD_AA = set('ACDEFGHIKLMNPQRSTVWY')


def get_memory_usage():
    """Get current memory usage in GB."""
    process = psutil.Process()
    mem_info = process.memory_info()
    return mem_info.rss / (1024 ** 3)


def clear_memory():
    """Aggressively clear memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def extract_protein_sequence(structure_file):
    """
    Extract protein sequence from PDB/CIF file.
    
    Args:
        structure_file: Path to PDB or CIF file
        
    Returns:
        str: Protein sequence (single-letter codes)
    """
    try:
        file_path = Path(structure_file)
        
        # Choose parser based on file extension
        if file_path.suffix == '.cif':
            parser = MMCIFParser(QUIET=True)
        else:
            parser = PDBParser(QUIET=True)
        
        structure = parser.get_structure('protein', str(file_path))
        
        # Extract sequence from all chains
        sequences = []
        for model in structure:
            for chain in model:
                chain_seq = []
                for residue in chain:
                    # Skip heteroatoms and water
                    if residue.id[0] != ' ':
                        continue
                    
                    # Get residue name
                    resname = residue.get_resname().strip()
                    
                    # Convert to single-letter code
                    try:
                        aa = seq1(resname)
                        if aa in STANDARD_AA:
                            chain_seq.append(aa)
                    except KeyError:
                        # Non-standard residue, skip
                        continue
                
                if chain_seq:
                    sequences.append(''.join(chain_seq))
        
        # Concatenate all chains
        full_sequence = ''.join(sequences)
        
        if not full_sequence:
            logger.warning(f"No valid sequence extracted from {file_path.name}")
            return None
        
        return full_sequence
        
    except Exception as e:
        logger.error(f"Failed to extract sequence from {structure_file}: {e}")
        return None
    finally:
        # Clean up
        if 'structure' in locals():
            del structure
        if 'parser' in locals():
            del parser
        gc.collect()


def load_esm2_model(model_name='esm2_t30_150M_UR50D', device='cuda'):
    """
    Load ESM-2 model with memory optimization.
    
    Args:
        model_name: ESM-2 model variant
        device: 'cuda' or 'cpu'
        
    Returns:
        model, alphabet, batch_converter
    """
    try:
        import esm
        
        # Clear memory before loading
        clear_memory()
        
        # Load model
        logger.info(f"Loading {model_name} model...")
        model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
        model = model.to(device)
        model.eval()
        
        # Disable gradient computation permanently
        for param in model.parameters():
            param.requires_grad = False
        
        batch_converter = alphabet.get_batch_converter()
        
        logger.info(f"Model loaded successfully on {device}")
        logger.info(f"Memory usage: {get_memory_usage():.2f} GB")
        
        return model, alphabet, batch_converter
        
    except ImportError:
        logger.error("ESM library not installed. Install with: pip install fair-esm")
        raise
    except Exception as e:
        logger.error(f"Failed to load ESM-2 model: {e}")
        raise


def generate_embedding(model, batch_converter, sequence, device='cuda', repr_layer=33, 
                      max_seq_len=1022, overlap=256):
    """
    Generate ESM-2 embedding for a sequence with NO information loss.
    For long sequences, uses sliding window with overlap and intelligent averaging.
    
    Strategy:
    - Short sequences (<= max_seq_len): Process normally
    - Long sequences: Use overlapping windows, weight center positions higher
    
    Args:
        model: ESM-2 model
        batch_converter: Batch converter
        sequence: Protein sequence
        device: Device to use
        repr_layer: Which layer to extract representations from
        max_seq_len: Maximum sequence length per window (1022 for ESM-2)
        overlap: Overlap between windows (higher = better quality, more compute)
        
    Returns:
        torch.Tensor: Embeddings [seq_len, embedding_dim] - COMPLETE, no information loss
    """
    try:
        seq_len = len(sequence)
        
        # Short sequence - process normally (no information loss possible)
        if seq_len <= max_seq_len:
            data = [("protein", sequence)]
            batch_labels, batch_strs, batch_tokens = batch_converter(data)
            batch_tokens = batch_tokens.to(device)
            
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
                    results = model(batch_tokens, repr_layers=[repr_layer], return_contacts=False)
            
            embeddings = results["representations"][repr_layer][0, 1:-1, :].cpu()
            
            del results, batch_tokens, batch_labels, batch_strs
            clear_memory()
            
            return embeddings
        
        # Long sequence - use overlapping sliding window
        logger.info(f"Processing long sequence ({seq_len} residues) with overlapping windows")
        
        # Get actual embedding dimension by processing a small test sequence
        test_seq = sequence[:10]
        test_data = [("protein", test_seq)]
        test_labels, test_strs, test_tokens = batch_converter(test_data)
        test_tokens = test_tokens.to(device)
        
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
                test_results = model(test_tokens, repr_layers=[repr_layer], return_contacts=False)
        
        embedding_dim = test_results["representations"][repr_layer].shape[-1]
        
        del test_results, test_tokens, test_labels, test_strs
        clear_memory()
        
        logger.info(f"Detected embedding dimension: {embedding_dim}")
        
        # Initialize accumulation arrays
        embeddings = torch.zeros(seq_len, embedding_dim)
        weights = torch.zeros(seq_len)
        
        # Calculate stride (window advances by this amount)
        stride = max_seq_len - overlap
        
        # Create weight profile: higher weight for center positions
        # This reduces boundary effects in overlapping regions
        position_weights = torch.ones(max_seq_len)
        if overlap > 0:
            # Cosine taper at edges
            taper_size = overlap // 2
            for i in range(taper_size):
                weight = 0.5 * (1 - np.cos(np.pi * i / taper_size))
                position_weights[i] = weight
                position_weights[-(i+1)] = weight
        
        # Process all windows
        num_windows = 0
        start = 0
        
        while start < seq_len:
            end = min(start + max_seq_len, seq_len)
            window_seq = sequence[start:end]
            window_len = len(window_seq)
            
            # Generate embedding for this window
            data = [("protein", window_seq)]
            batch_labels, batch_strs, batch_tokens = batch_converter(data)
            batch_tokens = batch_tokens.to(device)
            
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
                    results = model(batch_tokens, repr_layers=[repr_layer], return_contacts=False)
            
            window_emb = results["representations"][repr_layer][0, 1:-1, :].cpu()
            
            # Get weights for this window
            window_weights = position_weights[:window_len].clone()
            
            # Accumulate embeddings with weights
            embeddings[start:end] += window_emb * window_weights.unsqueeze(1)
            weights[start:end] += window_weights
            
            # Cleanup
            del results, batch_tokens, batch_labels, batch_strs, window_emb, window_weights
            clear_memory()
            
            num_windows += 1
            
            # Move to next window
            if end >= seq_len:
                break
            start += stride
        
        # Weighted average of overlapping regions (protect against division by zero)
        weights = torch.clamp(weights, min=1e-8)  # Prevent division by zero
        embeddings = embeddings / weights.unsqueeze(1)
        
        # Validate no NaN produced
        if torch.isnan(embeddings).any():
            logger.error(f"NaN detected in embeddings after averaging! Weights min: {weights.min()}")
            return None
        
        logger.info(f"✓ Processed {num_windows} overlapping windows - COMPLETE coverage (no truncation)")
        
        return embeddings
        
    except RuntimeError as e:
        if "out of memory" in str(e):
            logger.error(f"CUDA out of memory for sequence length {len(sequence)}")
            clear_memory()
            return None
        else:
            raise
    except Exception as e:
        logger.error(f"Failed to generate embedding: {e}")
        clear_memory()
        return None


def process_single_file(structure_file, output_dir, model, batch_converter, device, repr_layer, overlap):
    """Process a single structure file with memory cleanup."""
    
    try:
        file_path = Path(structure_file)
        pdb_id = file_path.stem.replace('_minimized', '')
        output_file = output_dir / f"{pdb_id}_esm2.pt"
        
        # Skip if already processed
        if output_file.exists():
            return {'status': 'skipped', 'pdb_id': pdb_id}
        
        # Extract sequence
        sequence = extract_protein_sequence(structure_file)
        if sequence is None:
            return {'status': 'error', 'pdb_id': pdb_id, 
                   'error': f"Failed to extract sequence"}
        
        seq_len = len(sequence)
        
        # Generate embedding (handles long sequences automatically)
        embedding = generate_embedding(model, batch_converter, sequence, device, repr_layer, overlap=overlap)
        if embedding is None:
            return {'status': 'error', 'pdb_id': pdb_id,
                   'error': f"Failed to generate embedding"}
        
        # Verify no information loss
        if embedding.shape[0] != seq_len:
            logger.error(f"Embedding length mismatch! Expected {seq_len}, got {embedding.shape[0]}")
            return {'status': 'error', 'pdb_id': pdb_id,
                   'error': f"Embedding length mismatch"}
        
        # Save embedding
        torch.save({
            'embedding': embedding,
            'sequence': sequence,
            'pdb_id': pdb_id,
            'seq_len': len(sequence),
            'embedding_dim': embedding.shape[1],
            'full_coverage': True  # Flag indicating complete sequence coverage
        }, output_file)
        
        # Clean up
        del embedding, sequence
        clear_memory()
        
        return {'status': 'success', 'pdb_id': pdb_id, 'seq_len': seq_len}
        
    except Exception as e:
        logger.error(f"Error processing {structure_file}: {e}")
        clear_memory()
        return {'status': 'error', 'pdb_id': pdb_id if 'pdb_id' in locals() else 'unknown',
               'error': str(e)}


def main():
    parser = argparse.ArgumentParser(
        description='Generate ESM-2 embeddings for protein structures (Memory Optimized)'
    )
    parser.add_argument(
        '--input_dir',
        required=True,
        help='Directory containing minimized protein structures'
    )
    parser.add_argument(
        '--output_dir',
        required=True,
        help='Output directory for ESM-2 embeddings'
    )
    parser.add_argument(
        '--model',
        default='esm2_t30_150M_UR50D',
        choices=['esm2_t12_35M_UR50D', 'esm2_t30_150M_UR50D', 'esm2_t33_650M_UR50D'],
        help='ESM-2 model variant (default: 150M)'
    )
    parser.add_argument(
        '--device',
        default='cuda' if torch.cuda.is_available() else 'cpu',
        choices=['cuda', 'cpu'],
        help='Device to use for inference'
    )
    parser.add_argument(
        '--repr_layer',
        type=int,
        default=None,
        help='Which layer to extract representations from (auto-detected if not specified)'
    )
    parser.add_argument(
        '--batch_interval',
        type=int,
        default=10,
        help='Clear memory every N structures (default: 10)'
    )
    parser.add_argument(
        '--max_seq_len',
        type=int,
        default=1022,
        help='Maximum sequence length per window (default: 1022)'
    )
    parser.add_argument(
        '--overlap',
        type=int,
        default=256,
        help='Overlap between windows for long sequences (default: 256, higher=better quality)'
    )
    
    args = parser.parse_args()
    
    # Validate device
    if args.device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        args.device = 'cpu'
    
    # Auto-detect representation layer
    if args.repr_layer is None:
        layer_map = {
            'esm2_t12_35M_UR50D': 12,
            'esm2_t30_150M_UR50D': 30,
            'esm2_t33_650M_UR50D': 33,
        }
        args.repr_layer = layer_map.get(args.model, 30)
        logger.info(f"Auto-detected repr_layer: {args.repr_layer}")
    
    input_path = Path(args.input_dir)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Collect structure files
    files = list(input_path.glob('*_minimized.pdb')) + list(input_path.glob('*_minimized.cif'))
    logger.info(f"Found {len(files)} minimized protein structures")
    
    if not files:
        logger.error(f"No minimized structures found in {input_path}")
        return
    
    # System info
    logger.info(f"System memory: {psutil.virtual_memory().total / (1024**3):.2f} GB")
    if args.device == 'cuda':
        logger.info(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    
    # Load ESM-2 model
    model, alphabet, batch_converter = load_esm2_model(args.model, args.device)
    
    # Process files
    success_count = 0
    error_count = 0
    skip_count = 0
    
    logger.info(f"Processing structures on {args.device}...")
    logger.info(f"Memory cleanup interval: every {args.batch_interval} structures")
    
    # Create progress bar
    pbar = tqdm(files, desc="ESM-2 Embeddings")
    
    for idx, structure_file in enumerate(pbar):
        # Get file info for display
        file_path = Path(structure_file)
        pdb_id = file_path.stem.replace('_minimized', '')
        
        # Update progress bar BEFORE processing
        pbar.set_postfix_str(f"Current: {pdb_id}")
        
        result = process_single_file(
            structure_file, output_path, model, batch_converter, 
            args.device, args.repr_layer, args.overlap
        )
        
        # Handle results
        status = result.get('status')
        if status == 'success':
            success_count += 1
            seq_len = result.get('seq_len', 0)
            pbar.set_postfix_str(f"✓ {pdb_id} ({seq_len} res) | Mem: {get_memory_usage():.1f}GB")
        elif status == 'skipped':
            skip_count += 1
            pbar.set_postfix_str(f"⊘ {pdb_id} (skipped)")
        elif status == 'error':
            error_count += 1
            error_msg = result.get('error', 'Unknown error')
            logger.warning(f"{pdb_id}: {error_msg}")
            pbar.set_postfix_str(f"✗ {pdb_id} (error)")
        
        # Periodic aggressive memory cleanup
        if (idx + 1) % args.batch_interval == 0:
            clear_memory()
            time.sleep(0.5)  # Brief pause to let system stabilize
    
    pbar.close()
    
    # Final cleanup
    del model, batch_converter, alphabet
    clear_memory()
    
    logger.info(f"ESM-2 embedding generation complete.")
    logger.info(f"Success: {success_count}, Skipped: {skip_count}, Errors: {error_count}")
    logger.info(f"Output saved to: {output_path}")
    logger.info(f"Final memory usage: {get_memory_usage():.2f} GB")


if __name__ == '__main__':
    main()