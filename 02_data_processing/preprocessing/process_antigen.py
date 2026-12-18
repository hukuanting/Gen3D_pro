import os
import subprocess
import argparse
from Bio.PDB import PDBParser, PDBIO, Select

# Add the utils directory to the path - use absolute path to ensure it works from any working directory
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
utils_dir = os.path.join(os.path.dirname(script_dir), 'utils')
sys.path.insert(0, utils_dir)
from pdb_io_fix import FixedPDBIO

project_root = os.path.dirname(os.path.dirname(script_dir))

scripts_dir = os.path.join(project_root, "02_data_processing", "feature_extraction")

class NonHetSelect(Select):
    """
    Selects only standard residues (not HETATM).
    """
    def accept_residue(self, residue):
        return residue.id[0] == ' '

def clean_pdb(input_pdb_path, output_pdb_path):
    """
    Removes HETATM and water molecules from a PDB file.
    
    Args:
        input_pdb_path (str): Path to the input PDB file.
        output_pdb_path (str): Path to save the cleaned PDB file.
    """
    parser = PDBParser()
    structure = parser.get_structure('protein', input_pdb_path)
    
    io = FixedPDBIO()
    io.set_structure(structure)
    io.save(output_pdb_path, NonHetSelect())
    print(f"Cleaned PDB saved to: {output_pdb_path}")

def run_command(command, working_dir='.'):
    """
    Runs a command in the specified directory and waits for it to complete.
    """
    print(f"Running command: {' '.join(command)}")
    process = subprocess.run(command, cwd=working_dir, capture_output=True, text=True)
    if process.returncode != 0:
        print(f"Error running command: {' '.join(command)}")
        print(process.stderr)
        raise RuntimeError(f"Command failed: {' '.join(command)}")
    print(process.stdout)
    print(f"Successfully ran: {' '.join(command)}")

def main():
    parser = argparse.ArgumentParser(description="Automated antigen feature extraction pipeline.")
    parser.add_argument("pdb_id", help="The PDB ID of the antigen (e.g., 3U69).")
    args = parser.parse_args()

    base_name = args.pdb_id
    raw_pdb_path = os.path.join(project_root, '01_raw_data', 'rcsb', f"{base_name}.pdb")
    processed_dir = os.path.join(project_root, '03_training_data', 'processed')

    if not os.path.exists(raw_pdb_path):
        print(f"Error: Input PDB file not found at {raw_pdb_path}")
        print("Please make sure the raw PDB file is in the 01_raw_data/rcsb/ directory.")
        return

    # --- Step 1: Clean PDB ---
    cleaned_pdb = os.path.join(processed_dir, f"{base_name}_cleaned.pdb")
    print("--- Starting PDB Cleanup ---")
    clean_pdb(raw_pdb_path, cleaned_pdb)

    # --- Step 2: Energy Minimization ---
    minimized_pdb = os.path.join(processed_dir, f"{base_name}_minimized.pdb")
    print("\n--- Starting Energy Minimization ---")
    run_command(["py", os.path.join(scripts_dir, "run_minimization.py"), cleaned_pdb, minimized_pdb])

    # --- Step 3: SASA Calculation ---
    sasa_pdb = os.path.join(processed_dir, f"{base_name}_sasa.pdb")
    print("\n--- Starting SASA Calculation ---")
    run_command(["py", os.path.join(scripts_dir, "calculate_sas.py"), minimized_pdb, sasa_pdb])

    # --- Step 4: Hydrophobicity Calculation ---
    hydrophobicity_pdb = os.path.join(processed_dir, f"{base_name}_hydrophobicity.pdb")
    print("\n--- Starting Hydrophobicity Calculation ---")
    run_command(["py", os.path.join(scripts_dir, "calculate_hydrophobicity.py"), minimized_pdb, hydrophobicity_pdb])

    # --- Step 5: Electrostatics Calculation ---
    pqr_file = os.path.join(processed_dir, f"{base_name}.pqr")
    print("\n--- Starting Electrostatics Calculation ---")
    # Run pdb2pqr
    pdb2pqr_path = os.path.join(project_root, "third_party/APBS-3.0.0_Windows", "bin", "pdb2pqr.exe")
    run_command([pdb2pqr_path, "--ff=AMBER", minimized_pdb, pqr_file])
    
    # Create apbs.in file
    apbs_in_content = f"""
    read
        mol pqr {os.path.basename(pqr_file)}
    end
    elec
        mg-auto
        dime 129 129 129
        cglen 200 200 200
        fglen 150 150 150
        cgcent mol 1
        fgcent mol 1
        mol 1
        lpbe
        bcfl sdh
        pdie 2.0
        sdie 78.54
        chgm spl2
        srfm smol
        srad 1.4
        swin 0.3
        temp 298.15
        calcenergy total
        calcforce no
        write pot dx {base_name}
    end
    quit
    """
    apbs_in_file = os.path.join(processed_dir, "apbs.in")
    with open(apbs_in_file, "w") as f:
        f.write(apbs_in_content)
    print(f"Created {apbs_in_file}")

    # Run APBS
    apbs_path = os.path.join(project_root, "third_party/APBS-3.0.0_Windows", "bin", "apbs.exe")
    run_command([apbs_path, os.path.basename(apbs_in_file)], working_dir=processed_dir)

    print("\n--- Feature Extraction Pipeline Complete ---")
    print("The final step, binding pocket identification, must be performed manually.")
    print(f"Please upload the '{os.path.basename(minimized_pdb)}' file from the '{processed_dir}' directory to the CASTp web server:")
    print("https://cfold.bme.uic.edu/castpfold/")

if __name__ == "__main__":
    main()