
import os
import sys
from pathlib import Path
from Bio.PDB import PDBIO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.archive.reader import iter_structure_files, parse_structure, structure_id

def cif_to_pdb(cif_file, pdb_file):
    structure = parse_structure(cif_file, "protein")
    io = PDBIO()
    io.set_structure(structure)
    io.save(pdb_file)

def convert_directory(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for cif_path in iter_structure_files(input_dir, formats=("mmcif",)):
        pdb_path = os.path.join(output_dir, structure_id(cif_path) + ".pdb")
        try:
            print(f"Converting {cif_path} to {pdb_path}...")
            cif_to_pdb(cif_path, pdb_path)
            print(f"Successfully converted {cif_path.name}")
        except Exception as e:
            print(f"Could not convert {cif_path.name}: {e}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: py cif_to_pdb.py <input_directory> <output_directory>")
        sys.exit(1)
    
    input_directory = sys.argv[1]
    output_directory = sys.argv[2]
    
    convert_directory(input_directory, output_directory)
