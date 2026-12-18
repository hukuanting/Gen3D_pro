import sys
from rdkit import Chem
from rdkit.Chem import AllChem
import pandas as pd
from pathlib import Path

def sequence_to_dna_mol(sequence):
    """
    Constructs a single-strand DNA molecule from a sequence using RDKit.
    Note: Building long DNA as one molecule in RDKit is memory-intensive.
    We will use a simpler approach: Generate a PDB with correct atom names for a basic B-form.
    Wait, RDKit doesn't have a simple 'MolFromSequence' for DNA.
    """
    # FASTER WORKAROUND:
    # Instead of full RDKit molecule (which is hard to bond for DNA),
    # I will provide a PDB file that has the minimal atoms for ALL backbone parts.
    # OpenMM's error was 'missing O atoms'. I will provide ALL 11 backbone atoms.
    pass

def generate_dna_pdb_full(sequence, output_path):
    print(f"  -> Generating Detailed PDB for {sequence}...")
    
    # Helix params
    rise = 3.38
    twist = 36.0
    radius = 9.0
    
    with open(output_path, 'w') as f:
        atom_idx = 1
        for i, base in enumerate(sequence):
            res_name = f"D{base}"
            res_seq = i + 1
            angle = math.radians(i * twist)
            z = i * rise
            
            # COORDINATE GENERATION (B-Helix approximation)
            # This time we provide enough atoms to SATISFY the template matcher.
            # Minimal set for Amber DNA: P, O5', C5', C4', O4', C3', O3', C2', C1', and Base-Nitrogen.
            
            # Helper
            def a(name, element, r, ang_off, z_off):
                nonlocal atom_idx
                cur_ang = angle + math.radians(ang_off)
                x = (radius + r) * math.cos(cur_ang)
                y = (radius + r) * math.sin(cur_ang)
                zz = z + z_off
                f.write(f"ATOM  {atom_idx:5d}  {name:<3} {res_name:<3} L{res_seq:4d}    {x:8.3f}{y:8.3f}{zz:8.3f}  1.00 20.00           {element}  \n")
                atom_idx += 1

            # Backbone (10 atoms)
            if i > 0: a("P", "P", 1.0, -10, -1.6)
            a("O5'", "O", 0.5, 0, -1.0)
            a("C5'", "C", 0.0, 0, -0.5)
            a("C4'", "C", -1.0, 5, 0.0)
            a("O4'", "O", -2.0, 10, 0.0)
            a("C3'", "C", -1.0, 5, 1.0)
            a("O3'", "O", 0.5, 0, 1.6)
            a("C2'", "C", -2.0, 15, 1.0)
            a("C1'", "C", -2.5, 15, 0.0)
            
            # Base (Just the connector)
            b_n = "N9" if base in ['A', 'G'] else "N1"
            a(b_n, "N", -4.0, 20, 0.0)
            
    return output_path

# Actually, I'll just put this logic back into the main pipeline script.

