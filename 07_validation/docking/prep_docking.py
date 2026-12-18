import pandas as pd
import numpy as np
import requests
from pathlib import Path
from Bio import PDB
from Bio.PDB import PDBIO, Select
import math

# --- Configuration ---
TARGET_PDB_ID = "1HUT"  # Thrombin + DNA Aptamer complex
OUTPUT_DIR = Path("07_validation/docking_prep")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Part 1: Fetch and Clean Target Protein ---

class NotDNA(Select):
    def accept_residue(self, residue):
        # 1HUT Chain A and B are Thrombin (Light/Heavy chains). 
        # Chain C is the inhibitor (D-Phe-Pro-Arg-Chloromethylketone).
        # Chain D is the DNA Aptamer.
        # We want to keep A and B. 
        # Note: 1HUT might have different chain IDs, let's be robust.
        # Standard Thrombin usually has L and H chains. In 1HUT it's A and B.
        return residue.get_parent().id in ['A', 'B']

def prepare_protein():
    pdb_path = OUTPUT_DIR / f"{TARGET_PDB_ID}.pdb"
    clean_pdb_path = OUTPUT_DIR / "thrombin_clean.pdb"
    
    if not pdb_path.exists():
        print(f"Downloading {TARGET_PDB_ID}...")
        url = f"https://files.rcsb.org/download/{TARGET_PDB_ID}.pdb"
        response = requests.get(url)
        if response.status_code == 200:
            with open(pdb_path, "wb") as f:
                f.write(response.content)
        else:
            print(f"Failed to download PDB: {response.status_code}")
            return None

    print(f"Cleaning {TARGET_PDB_ID} (Keeping chains A & B)...")
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure(TARGET_PDB_ID, pdb_path)
    
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(clean_pdb_path), select=NotDNA())
    print(f"Saved cleaned protein to: {clean_pdb_path}")
    return clean_pdb_path

# --- Part 2: Generate 3D DNA Structure (Simple B-Helix) ---

def generate_dna_pdb(sequence, output_path):
    """
    Generates a canonical B-DNA 3D structure from a sequence.
    This is a simplified geometric generator since we don't have a dedicated folder.
    """
    # B-DNA Parameters
    rise = 3.4  # Angstroms per base pair
    twist = 36.0 # Degrees per base pair
    radius = 10.0 # Approximate phosphate radius
    
    with open(output_path, 'w') as f:
        atom_serial = 1
        res_seq = 1
        
        for i, base in enumerate(sequence):
            # We will generate a simplified backbone trace (P atoms) for docking grids
            # or a simple coarse-grained representation.
            # To make it work with standard tools, we need at least P, C, N atoms.
            # Here we generate a 'pseudo-atom' representation or use a clever trick:
            # We'll map the sequence to a pre-calculated template or just generate coordinates.
            
            # Angle and Height
            angle_deg = i * twist
            angle_rad = math.radians(angle_deg)
            z = i * rise
            
            # Strand 1 (The Aptamer)
            x = radius * math.cos(angle_rad)
            y = radius * math.sin(angle_rad)
            
            # Write a P atom (Phosphate backbone approximation)
            # ATOM      1  P   DA A   1      10.000   0.000   0.000  1.00 20.00           P  
