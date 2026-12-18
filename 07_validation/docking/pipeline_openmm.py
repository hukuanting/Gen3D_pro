import os
import sys
import pandas as pd
import numpy as np
import math
from pathlib import Path
import openmm as mm
from openmm import app
from openmm import unit
from pdbfixer import PDBFixer

# --- Config ---
LOCAL_RECEPTOR_CIF = Path("test/TBA/fold_thrombin/fold_thrombin_model_0.cif")
WORK_DIR = Path("07_validation/docking_demo")
WORK_DIR.mkdir(parents=True, exist_ok=True)
INPUT_CSV = Path("06_inference/outputs/design_Thrombin_Directed/designed_aptamers_fold_thrombin_model_0_analyzed.csv")

def generate_dna_amber_standard(sequence, output_path):
    """
    Generates a PDB with standard atom names and terminal naming for AMBER.
    Focuses on getting the backbone O3' and O5' right for the forcefield.
    """
    print(f"  -> Generating AMBER-ready PDB for {len(sequence)}nt...")
    rise, twist, radius = 0.338, 36.0, 0.9 # nm
    
    with open(output_path, 'w') as f:
        atom_idx = 1
        for i, base in enumerate(sequence):
            # Termini naming: DA5 for 5', DA3 for 3', DA for internal
            if i == 0: res_name = f"D{base}5"
            elif i == len(sequence) - 1: res_name = f"D{base}3"
            else: res_name = f"D{base}"
            
            res_seq = i + 1
            angle = math.radians(i * twist)
            z = i * rise
            
            def w(name, element, r_off, ang_off, z_off):
                nonlocal atom_idx
                ang = angle + math.radians(ang_off)
                rr = radius + r_off
                x, y = rr * math.cos(ang), rr * math.sin(ang)
                zz = z + z_off
                # PDB coordinates are in Angstroms (nm * 10)
                f.write(f"ATOM  {atom_idx:5d}  {name:<3} {res_name:<3} L{res_seq:4d}    {x*10:8.3f}{y*10:8.3f}{zz*10:8.3f}  1.00 20.00           {element}  \n")
                atom_idx += 1

            # Backbone atoms - Essential for template matching
            # P, OP1, OP2 (Only if not 5' end)
            if i > 0:
                w("P", "P", 0.12, -15, -0.16)
                w("OP1", "O", 0.18, -20, -0.16)
                w("OP2", "O", 0.06, -10, -0.16)
            
            w("O5'", "O", 0.05, 0, -0.10)
            w("C5'", "C", 0.00, 0, -0.05)
            w("C4'", "C", -0.10, 5, 0.0)
            w("O4'", "O", -0.20, 10, 0.0)
            w("C3'", "C", -0.10, 5, 0.1)
            # O3' MUST be present for all residues (except maybe terminal, but Amber3 expects it)
            w("O3'", "O", 0.05, 0, 0.16)
            w("C2'", "C", -0.20, 15, 0.1)
            w("C1'", "C", -0.25, 15, 0.0)
            
            b_atom = "N9" if base in ['A', 'G'] else "N1"
            w(b_atom, "N", -0.40, 20, 0.0)
    return output_path

def step_3_run_simulation(receptor_pdb, sequence):
    print(f"\n[Step 3] Running GPU Accelerated Simulation (RTX 5080)...")
    
    # 1. Ligand Prep
    lig_raw = WORK_DIR / "ligand_raw.pdb"
    generate_dna_amber_standard(sequence, lig_raw)
    
    print("  -> Fixing Ligand with PDBFixer...")
    fixer = PDBFixer(filename=str(lig_raw))
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    
    lig_fixed = WORK_DIR / "ligand_fixed.pdb"
    with open(lig_fixed, 'w') as f:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, f)

    # 2. Setup System
    print("  -> Loading ForceField (Amber14 + TIP3P)...")
    forcefield = app.ForceField('amber14-all.xml', 'amber14/tip3p.xml')
    
    pdb_rec = app.PDBFile(str(receptor_pdb))
    pdb_lig = app.PDBFile(str(lig_fixed))
    modeller = app.Modeller(pdb_rec.topology, pdb_rec.positions)
    
    # Optimized Offset for Thrombin (Aptamers usually bind to Exosite I/II)
    # Placing it 2.0 nm away from center is usually near the surface
    print("  -> Placing ligand 2.0 nm from protein surface for stability testing...")
    pos_rec = np.array(pdb_rec.positions.value_in_unit(unit.nanometers))
    lig_pos = np.array(pdb_lig.positions.value_in_unit(unit.nanometers))
    new_pos_lig = (lig_pos - lig_pos.mean(axis=0)) + pos_rec.mean(axis=0) + np.array([2.0, 0.0, 0.0])
    modeller.add(pdb_lig.topology, new_pos_lig * unit.nanometers)
    
    print("  -> Solvating with standard Water Box (1.0nm padding)...")
    modeller.addSolvent(forcefield, padding=1.0*unit.nanometers, ionicStrength=0.15*unit.molar)
    
    print("  -> Creating System on GPU...")
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, 
                                    nonbondedCutoff=1.0*unit.nanometers, constraints=app.HBonds)
    
    # CUDA configuration
    try:
        platform = mm.Platform.getPlatformByName('CUDA')
        properties = {'Precision': 'mixed'}
    except Exception:
        platform = mm.Platform.getPlatformByName('CPU')
        properties = {}

    # Standard timestep for stability
    integrator = mm.LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
    simulation = app.Simulation(modeller.topology, system, integrator, platform, properties)
    simulation.context.setPositions(modeller.positions)
    
    print("  -> Minimizing Energy (Resolving initial stresses)...")
    simulation.minimizeEnergy(maxIterations=1000)
    print("  -> Energy Minimization Complete.")
    
    print("  -> Initializing Velocities at 300K...")
    simulation.context.setVelocitiesToTemperature(300*unit.kelvin)
    
    print("  -> Running MD (2000 steps, checking stability)...")
    out_pdb = WORK_DIR / 'complex_md_gpu.pdb'
    # Report more frequently to show activity
    simulation.reporters.append(app.PDBReporter(str(out_pdb), 200))
    simulation.reporters.append(app.StateDataReporter(sys.stdout, 100, step=True, potentialEnergy=True, temperature=True, speed=True))
    
    simulation.step(2000)
    print(f"\nSUCCESS! Results saved to: {out_pdb}")

def main():
    # Receptor
    print(f"[Step 1] Preparing Receptor...")
    clean_receptor = WORK_DIR / "receptor_fixed.pdb"
    # Even if it exists, PDBFixer is fast with local CIF
    fixer = PDBFixer(filename=str(LOCAL_RECEPTOR_CIF))
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    with open(clean_receptor, 'w') as f:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, f)

    # 2. Sequence Selection (Priority: Env Var > CSV > Default)
    env_seq = os.environ.get('TARGET_SEQUENCE')
    if env_seq:
        seq = env_seq.replace('N', 'A')
        print(f"  -> Using Sequence from Environment: {seq}")
    elif INPUT_CSV.exists():
        df = pd.read_csv(INPUT_CSV)
        seq = df.iloc[0]['sequence'].replace('N', 'A')
        print(f"  -> Selected Top Candidate from CSV: {seq}")
    else:
        seq = "GGTTGGTTGGTTGG"
        print(f"  -> Using Default Sequence: {seq}")

    # 3. Run
    step_3_run_simulation(clean_receptor, seq)

if __name__ == "__main__":
    main()
