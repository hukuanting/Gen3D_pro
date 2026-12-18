# ==============================================================================
#
# Protein Structure Preprocessing and Featurization Pipeline (v2)
#
# Author: Gemini
# Date: 2025-11-13
#
# Description:
# This script provides a robust, end-to-end pipeline for processing raw protein
# PDB files into graph-based feature representations suitable for deep learning.
#
# The pipeline follows these core steps for each protein:
#   1.  Clean & Repair: Uses PDBFixer to create a pure protein structure by
#       removing non-standard residues, heterogens (ligands, ions, nucleic acids),
#       and water. It then repairs the structure by adding missing atoms and
#       hydrogens. This is the foundational step.
#
#   2.  Energy Minimization: Performs energy minimization on the repaired
#       structure using OpenMM with the AMBER force field to produce a more
#       physically realistic conformation.
#
#   3.  Feature Extraction: A series of tools are run in parallel to calculate
#       physicochemical properties:
#       -   PDB2PQR & APBS: To calculate electrostatic potential.
#       -   fpocket: To identify binding pockets.
#       -   Shrake-Rupley Algorithm: To calculate Solvent Accessible Surface Area (SASA).
#       -   Kyte-Doolittle Scale: To determine residue-level hydrophobicity.
#
#   4.  Graph Assembly: All generated features (coordinates, electrostatics,
#       SASA, hydrophobicity, pocket information, etc.) are parsed and
#       aggregated into a single graph representation using PyTorch Geometric.
#       The final graph is saved as a .pt file.
#
# Error Handling:
# The script is designed to be robust. Failures in non-critical steps (e.g.,
# energy minimization, PDB2PQR) are logged, and the pipeline continues using
# the last valid structure. This maximizes the number of successfully
# processed proteins from a large, heterogeneous dataset.
#
# ==============================================================================

import os
import subprocess
import glob
import concurrent.futures
import shutil
import warnings
import numpy as np
import time
import logging
import re
from pathlib import Path
from dataclasses import dataclass, field

# Third-party imports
from tqdm import tqdm
from Bio.PDB import PDBParser, PDBIO, Select, NeighborSearch
from Bio.PDB.Polypeptide import is_aa
from pdbfixer import PDBFixer
from openmm.app import PDBFile, ForceField, Simulation, NoCutoff, HBonds
from openmm import LangevinMiddleIntegrator, Platform, unit
from Bio.PDB.SASA import ShrakeRupley
import torch
from torch_geometric.data import Data

# Suppress warnings from libraries
warnings.filterwarnings('ignore', category=UserWarning)

# --- Configuration ---

@dataclass
class PipelineConfig:
    """Configuration class for the data processing pipeline."""
    # --- Path Settings ---
    # It's recommended to use absolute paths
    project_root: Path = Path(__file__).resolve().parents[2]
    
    # Source directory for raw PDB files
    raw_data_dir: Path = project_root / "01_raw_data/finetune" / "pdb_structures"
    
    output_dir: Path = project_root / "03_training_data/finetune_data"

    # --- Tool Paths ---
    # Path to the APBS executable
    apbs_executable: Path = project_root / "third_party/APBS-3.0.0_Windows" / "bin" / "apbs.exe"

    # --- Subdirectory Names ---
    dir_names: dict = field(default_factory=lambda: {
        'cleaned_repaired': 'repaired',
        'minimized': 'minimized',
        'pqr': 'pqr',
        'apbs': 'apbs',
        'fpocket': 'fpocket',
        'sasa': 'sasa',
        'hydrophobicity': 'hydrophobicity',
        'final_graphs': 'final_graphs'
    })

    # --- Parameters ---
    # Number of parallel processes to use
    max_workers: int = os.cpu_count()
    # Distance cutoff in Angstroms for graph edge construction
    graph_edge_cutoff: float = 5.0
    # Timeout for external commands in seconds
    command_timeout: int = 1200  # 20 minutes

    def get_path(self, dir_key: str) -> Path:
        """Returns the absolute path for a given subdirectory key."""
        return self.output_dir / self.dir_names[dir_key]

# --- Logging Setup ---

def setup_logging(log_dir: Path):
    """Configures logging to file and console."""
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"data_processing_{time.strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - [%(processName)s] - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    # Quieter logging for external libraries
    logging.getLogger('openmm').setLevel(logging.WARNING)
    logging.getLogger('pdbfixer').setLevel(logging.WARNING)

def sanitize_pdb_file(input_path: Path, output_path: Path):
    """
    Reads a PDB file and fixes common formatting issues that cause PDBFixer to fail.
    Main issues addressed:
    1. HETATM records with residue names > 3 characters causing field misalignment
    2. Invalid coordinate formats
    3. Non-numeric residue sequence numbers
    """
    try:
        with open(input_path, 'r', encoding='utf-8', errors='ignore') as infile:
            lines = infile.readlines()

        fixed_lines = []
        line_number = 0
        fixes_applied = 0
        
        for line in lines:
            line_number += 1
            original_line = line
            
            if line.startswith(('ATOM', 'HETATM')):
                try:
                    # Check if this line has the field misalignment issue
                    # This happens when residue name (pos 17-20) is longer than 3 chars
                    if len(line) < 54:  # Line too short, skip
                        logging.warning(f"Skipping line {line_number} in {input_path.name}: Line too short")
                        continue
                    
                    # Extract potential residue name area (may be misaligned)
                    potential_res_name = line[17:22].strip()  # Look at 5 chars instead of 3
                    
                    # Check if we have a long residue name causing misalignment
                    if len(potential_res_name) > 3 and not line[20].isspace():
                        # This is likely a misaligned HETATM record
                        logging.info(f"Fixing misaligned HETATM record on line {line_number}: residue '{potential_res_name}'")
                        
                        # Reconstruct the line with proper field alignment
                        record_type = line[0:6]           # ATOM or HETATM
                        atom_serial = line[6:11]          # Atom serial number
                        atom_name = line[12:16]           # Atom name
                        alt_loc = line[16:17]             # Alternative location
                        
                        # Truncate residue name to 3 characters
                        res_name = potential_res_name[:3]
                        
                        # Find where the coordinates should start
                        # Look for the chain ID and residue sequence number pattern
                        remainder = line[17:]
                        
                        # Try to parse the shifted fields to find coordinates
                        # Pattern: [long_res_name] [chain] [res_seq] [spaces] [x] [y] [z]
                        import re
                        
                        # Look for coordinate pattern in the remainder
                        coord_match = re.search(r'([A-Z])\s*(\d+)\s+(-?\d+\.?\d*)\s+(-?\d+\.?\d*)\s+(-?\d+\.?\d*)', remainder)
                        
                        if coord_match:
                            chain_id = coord_match.group(1)
                            res_seq = coord_match.group(2)
                            x_coord = coord_match.group(3)
                            y_coord = coord_match.group(4)
                            z_coord = coord_match.group(5)
                            
                            # Reconstruct with proper alignment
                            fixed_line = (
                                f"{record_type}"                    # 0-6: Record type
                                f"{atom_serial}"                    # 6-11: Atom serial
                                f"{atom_name}"                      # 12-16: Atom name  
                                f"{alt_loc}"                        # 16-17: Alt loc
                                f"{res_name:3s}"                    # 17-20: Residue name (3 chars)
                                f" "                                # 20-21: Space
                                f"{chain_id}"                       # 21-22: Chain ID
                                f"{int(res_seq):4d}"                # 22-26: Residue seq num
                                f"    "                             # 26-30: Insert code + spaces
                                f"{float(x_coord):8.3f}"            # 30-38: X coordinate
                                f"{float(y_coord):8.3f}"            # 38-46: Y coordinate  
                                f"{float(z_coord):8.3f}"            # 46-54: Z coordinate
                            )
                            
                            # Add the rest of the line (occupancy, B-factor, etc.)
                            rest_match = re.search(r'-?\d+\.?\d*\s+(-?\d+\.?\d*)\s+(-?\d+\.?\d*)\s*(.*)', remainder)
                            if rest_match and len(rest_match.groups()) >= 3:
                                occupancy = rest_match.group(1) if rest_match.group(1) else "1.00"
                                b_factor = rest_match.group(2) if rest_match.group(2) else "20.00"
                                element_etc = rest_match.group(3) if rest_match.group(3) else ""
                                
                                fixed_line += f"  {float(occupancy):5.2f}{float(b_factor):6.2f}           {element_etc.strip()}"
                            else:
                                fixed_line += "  1.00 20.00"
                            
                            line = fixed_line.rstrip() + "\n"
                            fixes_applied += 1
                            
                        else:
                            # Can't parse coordinates, skip this line
                            logging.warning(f"Skipping line {line_number} in {input_path.name}: Can't parse misaligned coordinates")
                            continue
                    
                    # Now validate coordinates in the (potentially fixed) line
                    try:
                        x_coord = line[30:38].strip()
                        y_coord = line[38:46].strip() 
                        z_coord = line[46:54].strip()
                        
                        if not x_coord or not y_coord or not z_coord:
                            logging.warning(f"Skipping line {line_number} in {input_path.name}: Missing coordinates")
                            continue
                            
                        # Validate coordinates are numbers
                        float(x_coord)
                        float(y_coord)
                        float(z_coord)
                        
                        # Fix residue sequence number if needed
                        res_seq = line[22:26]
                        if not res_seq.strip().isdigit():
                            cleaned_res_seq = ''.join(filter(str.isdigit, res_seq))
                            if cleaned_res_seq:
                                line = line[:22] + cleaned_res_seq.rjust(4) + line[26:]
                            else:
                                logging.warning(f"Skipping line {line_number} in {input_path.name}: Invalid residue number")
                                continue
                        
                        fixed_lines.append(line)
                        
                    except (ValueError, IndexError) as e:
                        logging.warning(f"Skipping line {line_number} in {input_path.name}: Invalid coordinates - {e}")
                        continue
                        
                except Exception as e:
                    logging.warning(f"Skipping line {line_number} in {input_path.name}: Processing error - {e}")
                    continue
            else:
                # Keep non-ATOM/HETATM lines as-is
                fixed_lines.append(line)
        
        # Write the fixed file
        with open(output_path, 'w', encoding='utf-8') as outfile:
            for line in fixed_lines:
                outfile.write(line)
                
        atom_count = len([l for l in fixed_lines if l.startswith(('ATOM', 'HETATM'))])
        logging.info(f"Sanitized {input_path.name}: kept {atom_count} valid ATOM/HETATM records, applied {fixes_applied} formatting fixes")
        
    except Exception as e:
        # If sanitization fails completely, copy the original file
        shutil.copy2(input_path, output_path)
        logging.warning(f"Could not sanitize {input_path.name}, using original. Reason: {e}")

def fix_pqr_file(file_path: Path):
    """
    Cleans up a PQR file to make it compatible with APBS.
    APBS is strict about formatting, especially concatenated fields.
    """
    if not file_path.exists():
        return # Nothing to fix
    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        cleaned_lines = []
        for line in lines:
            if line.startswith(('ATOM', 'HETATM')):
                # This regex finds a digit followed by a hyphen (e.g., "1-2.345")
                # and inserts a space to prevent fields from merging.
                corrected_line = re.sub(r'(\d)-', r'\\1 -', line.rstrip()) + '\n'
                cleaned_lines.append(corrected_line)
            elif line.strip() in ['TER', 'END', 'ENDMDL']:
                cleaned_lines.append(line)

        with open(file_path, 'w') as f:
            f.writelines(cleaned_lines)
    except Exception as e:
        logging.warning(f"Failed to fix PQR file {file_path.name}. APBS may fail. Reason: {e}")


# ==============================================================================
# === STAGE 1: CLEAN & REPAIR
# ==============================================================================

class ProteinSelect(Select):
    """
    Selects only standard amino acid residues, ignoring HETATMs and non-standard residues.
    """
    def accept_residue(self, residue):
        """
        Accepts a residue if it is a standard amino acid.
        """
        # The residue identifier is a tuple (hetfield, sequence identifier, insertion code).
        # A hetfield of ' ' indicates a standard residue.
        # is_aa() checks if the residue name is one of the 20 standard amino acids.
        return residue.get_id()[0] == ' ' and is_aa(residue.get_resname(), standard=True)

def clean_and_repair_pdb(input_pdb: Path, output_pdb: Path):
    """
    Uses a strict protein-only filter and PDBFixer to clean and repair a PDB file.
    - First, rigorously removes all non-protein atoms (nucleic acids, ligands, etc.).
    - Then, uses PDBFixer to repair the remaining protein structure (add atoms/hydrogens).
    """
    temp_sanitized_pdb = None
    protein_only_pdb = None
    try:
        # --- Pre-sanitization Step ---
        # Fixes basic PDB formatting issues before any parsing.
        temp_sanitized_pdb = output_pdb.with_suffix(".sanitized.pdb")
        sanitize_pdb_file(input_pdb, temp_sanitized_pdb)

        # --- Strict Protein-Only Filtering ---
        # Use Bio.PDB with a custom selector to create a file with only standard amino acids.
        # This is more reliable than PDBFixer's heterogen removal for mixed structures.
        parser = PDBParser(PERMISSIVE=True, QUIET=True)
        structure = parser.get_structure("temp_struct", temp_sanitized_pdb)
        
        protein_only_pdb = output_pdb.with_suffix(".protein_only.pdb")
        io = PDBIO()
        io.set_structure(structure)
        io.save(str(protein_only_pdb), select=ProteinSelect())

        # --- Validation after Filtering ---
        # Check if any protein atoms remain after our strict filtering.
        if not protein_only_pdb.exists() or protein_only_pdb.stat().st_size < 100:
            raise RuntimeError("No standard protein residues found in the file.")

        # --- PDBFixer Repair on Protein-Only Structure ---
        # Now, use PDBFixer on the guaranteed protein-only file.
        fixer = PDBFixer(str(protein_only_pdb))
        
        # The structure is already clean of non-standard residues.
        # We just need to fix missing atoms and add hydrogens.
        fixer.findMissingResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.0)
        
        # --- Write Final Repaired PDB ---
        with open(output_pdb, 'w') as f:
            PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)
        
        # Final validation of the output file.
        if not output_pdb.exists() or output_pdb.stat().st_size < 100:
            raise RuntimeError("Final output file is empty or too small after PDBFixer.")
            
    except Exception as e:
        raise RuntimeError(f"PDB cleaning/repair failed for {input_pdb.name}. Reason: {e}") from e
    finally:
        # Ensure all temporary files are removed
        if temp_sanitized_pdb and temp_sanitized_pdb.exists():
            try:
                os.remove(temp_sanitized_pdb)
            except:
                pass
        if protein_only_pdb and protein_only_pdb.exists():
            try:
                os.remove(protein_only_pdb)
            except:
                pass

# ==============================================================================
# === STAGE 2: ENERGY MINIMIZATION
# ==============================================================================

def minimize_structure(input_pdb: Path, output_pdb: Path):
    """Enhanced structure minimization with better error handling for problematic residues"""
    temp_pdb = input_pdb.with_suffix('.temp_min.pdb')
    
    try:
        # Pre-process with PDBFixer to handle disulfide bonds and other issues
        fixer = PDBFixer(str(input_pdb))
        fixer.findMissingResidues()
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        
        with open(temp_pdb, 'w') as f:
            PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)
        
        # Platform selection
        try:
            platform = Platform.getPlatformByName('CUDA')
            properties = {'CudaPrecision': 'mixed'}
        except:
            try:
                platform = Platform.getPlatformByName('OpenCL')
                properties = {'OpenCLPrecision': 'mixed'}
            except:
                platform = Platform.getPlatformByName('CPU')
                properties = {}

        pdb = PDBFile(str(temp_pdb))
        
        # Try multiple force field options for better compatibility
        force_field_options = [
            ['amber14/protein.ff14SB.xml', 'amber14/tip3pfb.xml'],
            ['amber99sb.xml', 'tip3p.xml'],
            ['amber03.xml', 'tip3p.xml']
        ]
        
        simulation = None
        last_error = None
        
        for ff_files in force_field_options:
            try:
                forcefield = ForceField(*ff_files)
                system = forcefield.createSystem(
                    pdb.topology, 
                    nonbondedMethod=NoCutoff, 
                    constraints=HBonds,
                    rigidWater=False,
                    removeCMMotion=False
                )
                
                integrator = LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
                simulation = Simulation(pdb.topology, system, integrator, platform, properties)
                simulation.context.setPositions(pdb.positions)
                
                # Test if setup worked
                simulation.context.getState(getPositions=True, getEnergy=True)
                logging.info(f"Using force field: {ff_files} for {input_pdb.name}")
                break
                
            except Exception as e:
                last_error = e
                logging.debug(f"Force field {ff_files} failed for {input_pdb.name}: {e}")
                continue
        
        if simulation is None:
            raise RuntimeError(f"All force fields failed. Last error: {last_error}")
        
        # Conservative minimization with more iterations
        simulation.minimizeEnergy(maxIterations=500, tolerance=1.0*unit.kilojoule/(unit.mole*unit.nanometer))
        
        with open(output_pdb, 'w') as f:
            state = simulation.context.getState(getPositions=True)
            PDBFile.writeFile(simulation.topology, state.getPositions(), f, keepIds=True)
            
    except Exception as e:
        raise RuntimeError(f"OpenMM minimization failed for {input_pdb.name}. Reason: {e}") from e
    finally:
        if temp_pdb.exists():
            try: 
                temp_pdb.unlink()
            except: 
                pass

# ==============================================================================
# === STAGE 3: FEATURE EXTRACTION
# ==============================================================================

def run_external_command(command: list, timeout: int):
    """A helper to run external shell commands."""
    process = subprocess.run(
        command,
        capture_output=True,
        text=True,
        shell=False,
        timeout=timeout
    )
    if process.returncode != 0:
        stderr = process.stderr.strip()
        raise RuntimeError(f"Command `{' '.join(command)}` failed. Stderr: {stderr}")

def run_pdb2pqr(input_pdb: Path, output_pqr: Path, timeout: int):
    """Generates a PQR file from a PDB file using pdb2pqr30."""
    command = [
        "pdb2pqr30",
        "--ff=AMBER",
        "--with-ph=7.0",
        "--drop-water",
        "--nodebump",
        "--noopt",
        "--keep-chain",
        str(input_pdb),
        str(output_pqr)
    ]
    run_external_command(command, timeout)

def run_apbs(pqr_file: Path, output_dir: Path, apbs_exe: Path, timeout: int):
    """Enhanced APBS with better error handling and robust parameters"""
    base_name = pqr_file.stem
    apbs_input_file = output_dir / f"apbs_{base_name}.in"
    
    # Validate inputs
    if not pqr_file.exists() or pqr_file.stat().st_size == 0:
        raise ValueError(f"Invalid PQR file: {pqr_file}")
    
    if not apbs_exe.exists():
        raise FileNotFoundError(f"APBS executable not found: {apbs_exe}")
    
    # Copy PQR file to APBS working directory to avoid path issues
    local_pqr = output_dir / pqr_file.name
    if not local_pqr.exists():
        shutil.copy2(pqr_file, local_pqr)
    
    # More robust APBS input with smaller grids and physiological conditions
    apbs_in_content = f"""
read
    mol pqr {pqr_file.name}
end
elec
    mg-auto
    dime 65 65 65
    cglen 120 120 120
    fglen 80 80 80
    cgcent mol 1
    fgcent mol 1
    mol 1
    lpbe
    bcfl sdh
    ion charge 1 conc 0.150 radius 2.0
    ion charge -1 conc 0.150 radius 1.8
    pdie 2.0
    sdie 78.54
    chgm spl2
    srfm smol
    srad 1.4
    sdens 10.0
    temp 298.15
    calcenergy total
    calcforce no
    write pot dx {base_name}
end
quit
"""
    
    try:
        with open(apbs_input_file, "w") as f:
            f.write(apbs_in_content)
        
        command = [str(apbs_exe), apbs_input_file.name]
        result = subprocess.run(command, cwd=output_dir, capture_output=True, text=True, timeout=timeout)
        
        if result.returncode != 0:
            error_details = []
            if result.stderr: error_details.append(f"STDERR: {result.stderr[:300]}")
            if result.stdout: error_details.append(f"STDOUT: {result.stdout[:300]}")
            
            # Add specific error hints
            if "virtual socket" in result.stdout or "Error reading molecules" in result.stdout:
                error_details.append("HINT: PQR file path or format issue")
            elif "FORTRAN STOP" in result.stdout:
                error_details.append("HINT: Grid dimensions too large for molecule")
            
            raise RuntimeError(f"APBS exit code {result.returncode}. {' | '.join(error_details)}")
        
        # Verify output
        expected_output = output_dir / f"{base_name}.dx"
        if not expected_output.exists():
            raise RuntimeError("APBS completed but no output file generated")
            
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"APBS timed out after {timeout}s")
    finally:
        # Clean up temporary files
        try:
            if apbs_input_file.exists():
                apbs_input_file.unlink()
            if local_pqr.exists() and local_pqr != pqr_file:
                local_pqr.unlink()
        except:
            pass

def run_fpocket(input_pdb: Path, output_dir: Path, timeout: int):
    """Runs fpocket to identify binding pockets."""
    if not shutil.which("docker"):
        raise EnvironmentError("Docker is not installed or not in PATH. fpocket cannot be run.")
    
    pdb_dir = input_pdb.parent
    pdb_filename = input_pdb.name
    
    command = [
        "docker", "run", "--rm",
        "-v", f"{pdb_dir}:/data",
        "fpocket/fpocket",
        "fpocket", "-f", f"/data/{pdb_filename}"
    ]
    run_external_command(command, timeout)
    
    # Move the output directory to the correct location
    fpocket_out_src = pdb_dir / f"{input_pdb.stem}_out"
    if fpocket_out_src.exists():
        shutil.move(str(fpocket_out_src), str(output_dir))

def calculate_sasa(input_pdb: Path, output_pdb: Path):
    """Calculates SASA using BioPython and stores it in the B-factor column."""
    try:
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("sasa_struct", input_pdb)
        sr = ShrakeRupley()
        sr.compute(structure, level="A")
        
        for atom in structure.get_atoms():
            sasa_value = atom.sasa if hasattr(atom, 'sasa') else 0.0
            atom.set_bfactor(sasa_value)
            
        io = PDBIO()
        io.set_structure(structure)
        io.save(str(output_pdb))
    except Exception as e:
        raise RuntimeError(f"SASA calculation failed for {input_pdb.name}. Reason: {e}") from e

def calculate_hydrophobicity(input_pdb: Path, output_pdb: Path):
    """Calculates residue hydrophobicity and stores it in the B-factor column."""
    # Kyte-Doolittle hydrophobicity scale
    hydrophobicity_scale = {
        'ALA': 1.8, 'ARG': -4.5, 'ASN': -3.5, 'ASP': -3.5, 'CYS': 2.5,
        'GLN': -3.5, 'GLU': -3.5, 'GLY': -0.4, 'HIS': -3.2, 'ILE': 4.5,
        'LEU': 3.8, 'LYS': -3.9, 'MET': 1.9, 'PHE': 2.8, 'PRO': -1.6,
        'SER': -0.8, 'THR': -0.7, 'TRP': -0.9, 'TYR': -1.3, 'VAL': 4.2,
        'ASX': -3.5, 'GLX': -3.5, 'UNK': 0.0
    }
    try:
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("hydro_struct", input_pdb)
        
        for residue in structure.get_residues():
            resname = residue.get_resname().upper()
            value = hydrophobicity_scale.get(resname, 0.0)
            for atom in residue:
                atom.set_bfactor(value)
        
        io = PDBIO()
        io.set_structure(structure)
        io.save(str(output_pdb))
    except Exception as e:
        raise RuntimeError(f"Hydrophobicity calculation failed for {input_pdb.name}. Reason: {e}") from e

# ==============================================================================
# === STAGE 4: GRAPH ASSEMBLY
# ==============================================================================

# --- Feature Parsing Helpers ---

def parse_dx_file(dx_file: Path):
    """Parses an APBS .dx file to get the electrostatic potential grid."""
    if not dx_file.exists(): return None, None, None
    with open(dx_file, 'r') as f:
        lines = f.readlines()
    
    grid_counts, origin, delta = None, None, None
    data_follows_index, total_items = -1, 0
    
    for i, line in enumerate(lines):
        parts = line.split()
        if line.startswith('object 1 class gridpositions counts'):
            grid_counts = [int(p) for p in parts[-3:]]
        elif line.startswith('origin'):
            origin = [float(p) for p in parts[-3:]]
        elif line.startswith('delta'):
            if delta is None: delta = [0.0, 0.0, 0.0]
            if float(parts[1]) != 0: delta[0] = float(parts[1])
            if float(parts[2]) != 0: delta[1] = float(parts[2])
            if float(parts[3]) != 0: delta[2] = float(parts[3])
        elif "items" in line and "data follows" in line:
            total_items = int(parts[parts.index("items") + 1])
            data_follows_index = i + 1
            break
            
    if not all([grid_counts, origin, delta, total_items > 0]): return None, None, None
    
    # Parse numerical data more carefully, skipping non-numeric values
    flat_data = []
    for line in lines[data_follows_index:]:
        for value in line.split():
            try:
                # Try to convert to float, skip if it's not a number
                if value.replace('.', '').replace('-', '').replace('+', '').replace('e', '').replace('E', '').isdigit() or value.replace('.', '').replace('-', '').isdigit():
                    flat_data.append(float(value))
                elif len(flat_data) >= total_items:
                    break  # We have enough data
            except ValueError:
                # Skip non-numeric values like "attribute" 
                continue
        if len(flat_data) >= total_items:
            break
    
    if len(flat_data) < total_items:
        logging.warning(f"DX file parsing: Expected {total_items} values, got {len(flat_data)}")
        return None, None, None
    
    grid = np.array(flat_data[:total_items], dtype=np.float32).reshape(grid_counts)
    return grid, np.array(origin), np.array(delta)

def parse_b_factor_from_pdb(pdb_file: Path):
    """Parses a PDB file and returns a map of atom identifiers to B-factors."""
    if not pdb_file.exists(): return {}
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("b_factor_struct", pdb_file)
    return {atom.get_full_id(): atom.get_bfactor() for atom in structure.get_atoms()}

def get_pocket_atom_ids(fpocket_dir: Path):
    """Parses fpocket output to get a set of pocket atom identifiers."""
    pocket_ids = set()
    if not fpocket_dir.exists(): return pocket_ids
    
    pockets_pdb = fpocket_dir / "pockets" / "all_pockets_atm.pdb"
    if not pockets_pdb.exists(): return pocket_ids
    
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pockets", pockets_pdb)
    return {atom.get_full_id() for atom in structure.get_atoms()}

def get_hbond_features(pdb_file: Path):
    """Extract hydrogen bond donor and acceptor atoms."""
    donors, acceptors = set(), set()
    if not pdb_file.exists():
        return donors, acceptors
    
    try:
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure('protein', pdb_file)
        
        all_atoms = list(structure.get_atoms())
        heavy_atoms = [a for a in all_atoms if a.element.strip() != 'H']
        hydrogens = [a for a in all_atoms if a.element.strip() == 'H']

        hydrogen_search = NeighborSearch(hydrogens)

        for atom in heavy_atoms:
            full_id = atom.get_full_id()
            
            # Potential acceptors (N, O atoms)
            if atom.element.strip() in ['N', 'O']: 
                acceptors.add(full_id)

            # Potential donors (N, O, S atoms with nearby hydrogens)
            if atom.element.strip() in ['N', 'O', 'S']:
                nearby_hydrogens = hydrogen_search.search(atom.get_coord(), 1.2, 'A')
                if nearby_hydrogens:
                    donors.add(full_id)

    except Exception as e:
        logging.warning(f"H-bond feature extraction failed: {e}")
    
    return donors, acceptors

def get_interface_residues(pdb_file: Path, distance_threshold: float = 4.5):
    """Identify interface residues (for protein-only structures, returns empty set)."""
    # For protein-only structures, there are no interfaces
    # This function is included for compatibility with pretraining pipeline
    return set()

# --- Main Featurizer ---

class GraphFeaturizer:
    """Assembles features and creates a PyTorch Geometric graph."""
    def __init__(self, base_name: str, config: PipelineConfig):
        self.base_name = base_name
        self.cfg = config
        self.sasa_map = {}
        self.hydro_map = {}
        self.pocket_ids = set()
        self.electrostatics_grid = None
        self.grid_origin = None
        self.grid_delta = None
        self.donor_atoms = set()
        self.acceptor_atoms = set()
        self.interface_atoms = set()

    def load_features(self):
        """Loads all pre-calculated feature files."""
        sasa_file = self.cfg.get_path('sasa') / f"{self.base_name}_sasa.pdb"
        self.sasa_map = parse_b_factor_from_pdb(sasa_file)

        hydro_file = self.cfg.get_path('hydrophobicity') / f"{self.base_name}_hydrophobicity.pdb"
        self.hydro_map = parse_b_factor_from_pdb(hydro_file)

        fpocket_dir = self.cfg.get_path('fpocket') / self.base_name
        self.pocket_ids = get_pocket_atom_ids(fpocket_dir)

        dx_file = self.cfg.get_path('apbs') / f"{self.base_name}.dx"
        self.electrostatics_grid, self.grid_origin, self.grid_delta = parse_dx_file(dx_file)
        
        # Load H-bond features from the repaired PDB (has hydrogens)
        repaired_pdb = self.cfg.get_path('cleaned_repaired') / f"{self.base_name}_repaired.pdb"
        self.donor_atoms, self.acceptor_atoms = get_hbond_features(repaired_pdb)
        
        # Load interface features (empty for protein-only structures)
        self.interface_atoms = get_interface_residues(repaired_pdb)

    def get_electrostatic_value(self, coord):
        """Interpolates the electrostatic potential value at a given coordinate."""
        if self.electrostatics_grid is None: return 0.0
        
        indices = np.floor((coord - self.grid_origin) / self.grid_delta).astype(int)
        if np.all(0 <= indices) and np.all(indices < self.electrostatics_grid.shape):
            return self.electrostatics_grid[tuple(indices)]
        return 0.0

    def create_graph(self, structure_pdb: Path, output_graph_file: Path):
        """Builds and saves the final graph feature file."""
        self.load_features()
        
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(self.base_name, structure_pdb)
        atoms = list(structure.get_atoms())
        
        if not atoms:
            raise ValueError("Structure contains no atoms for graph construction.")

        node_features, atom_coords = [], []
        for atom in atoms:
            full_id = atom.get_full_id()
            coords = atom.get_coord()
            
            # Calculate all 6 features to match pretraining pipeline
            # Order: [elec_val, hydro_val, sasa_val, pocket_val, hbond_val, interface_val]
            
            elec_val = np.clip(self.get_electrostatic_value(coords), -10.0, 10.0) / 10.0
            hydro_val = self.hydro_map.get(full_id, 0.0) / 4.5  # Normalize by approx max scale
            sasa_val = np.clip(self.sasa_map.get(full_id, 0.0), 0.0, 50.0) / 50.0
            pocket_val = 1.0 if full_id in self.pocket_ids else 0.0
            
            # H-bond feature: 1.0 for donors, -1.0 for acceptors, 0.0 for neither
            hbond_val = 1.0 if full_id in self.donor_atoms else -1.0 if full_id in self.acceptor_atoms else 0.0
            
            # Interface feature (always 0.0 for protein-only structures)
            interface_val = 1.0 if full_id in self.interface_atoms else 0.0
            
            node_features.append([elec_val, hydro_val, sasa_val, pocket_val, hbond_val, interface_val])
            atom_coords.append(coords)

        x = torch.tensor(node_features, dtype=torch.float32)
        pos = torch.tensor(atom_coords, dtype=torch.float32)

        # Build graph edges based on distance
        ns = NeighborSearch(atoms)
        edge_pairs = ns.search_all(self.cfg.graph_edge_cutoff, 'A')
        
        atom_to_idx = {atom.get_full_id(): i for i, atom in enumerate(atoms)}
        edge_index_list = [[atom_to_idx[a1.get_full_id()], atom_to_idx[a2.get_full_id()]] for a1, a2 in edge_pairs]
        
        edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()

        # Create and save the graph data object
        graph_data = Data(x=x, edge_index=edge_index, pos=pos)
        torch.save(graph_data, output_graph_file)

# ==============================================================================
# === MAIN PIPELINE ORCHESTRATOR
# ==============================================================================

def process_single_pdb(pdb_file: Path, config: PipelineConfig):
    """
    Runs the full preprocessing and featurization pipeline for a single PDB file.
    """
    base_name = pdb_file.stem
    log_messages = []
    
    # Define paths for all intermediate and final files
    repaired_pdb = config.get_path('cleaned_repaired') / f"{base_name}_repaired.pdb"
    minimized_pdb = config.get_path('minimized') / f"{base_name}_minimized.pdb"
    pqr_file = config.get_path('pqr') / f"{base_name}.pqr"
    apbs_dir = config.get_path('apbs')
    fpocket_dir = config.get_path('fpocket') / base_name
    sasa_pdb = config.get_path('sasa') / f"{base_name}_sasa.pdb"
    hydro_pdb = config.get_path('hydrophobicity') / f"{base_name}_hydrophobicity.pdb"
    final_graph = config.get_path('final_graphs') / f"{base_name}.pt"

    if final_graph.exists():
        return "SKIPPED", [], base_name

    # --- Stage 1: Clean & Repair ---
    try:
        if not repaired_pdb.exists():
            clean_and_repair_pdb(pdb_file, repaired_pdb)
    except Exception as e:
        logging.error(f"CRITICAL [Clean/Repair]: PDB cleaning failed for {base_name}. Reason: {e}", exc_info=False)
        return "FAILURE", [f"PDB cleaning failed: {e}"], base_name

    # --- Stage 2: Minimize ---
    pdb_for_features = repaired_pdb  # Default to repaired if minimization fails
    if minimized_pdb.exists():
        pdb_for_features = minimized_pdb
    else:
        try:
            minimize_structure(repaired_pdb, minimized_pdb)
            pdb_for_features = minimized_pdb
        except Exception as e:
            log_messages.append(f"Minimization failed: {e}")

    # --- Stage 3: Feature Extraction ---
    # PDB2PQR and APBS
    try:
        if not pqr_file.exists():
            run_pdb2pqr(pdb_for_features, pqr_file, config.command_timeout)
        
        if pqr_file.exists():
            fix_pqr_file(pqr_file) # Fix PQR file before APBS
            if not (apbs_dir / f"{base_name}.dx").exists():
                run_apbs(pqr_file, apbs_dir, config.apbs_executable, config.command_timeout)
    except Exception as e:
        log_messages.append(f"PDB2PQR/APBS failed: {e}")
        
    # fpocket
    try:
        if not fpocket_dir.exists():
            run_fpocket(pdb_for_features, fpocket_dir, config.command_timeout)
    except Exception as e:
        log_messages.append(f"fpocket failed: {e}")

    # SASA
    try:
        if not sasa_pdb.exists():
            calculate_sasa(pdb_for_features, sasa_pdb)
    except Exception as e:
        log_messages.append(f"SASA failed: {e}")

    # Hydrophobicity
    try:
        if not hydro_pdb.exists():
            calculate_hydrophobicity(pdb_for_features, hydro_pdb)
    except Exception as e:
        log_messages.append(f"Hydrophobicity failed: {e}")

    # --- Stage 4: Graph Assembly ---
    try:
        featurizer = GraphFeaturizer(base_name, config)
        featurizer.create_graph(pdb_for_features, final_graph)
    except Exception as e:
        logging.error(f"CRITICAL [Graph Assembly]: Graph construction failed for {base_name}. Reason: {e}", exc_info=False)
        return "FAILURE", [f"Graph assembly failed: {e}"], base_name

    return "SUCCESS", log_messages, base_name

# ==============================================================================
# === SCRIPT ENTRYPOINT
# ==============================================================================

def main():
    """Main function to set up and run the pipeline."""
    config = PipelineConfig()
    
    # Setup logging
    setup_logging(config.output_dir)
    logging.info("Starting data preparation script (v3 - with PDB format fixing)...")
    logging.info(f"Configuration: {config}")

    # Create all necessary output directories
    for dir_path in config.dir_names.values():
        (config.output_dir / dir_path).mkdir(parents=True, exist_ok=True)
        
    # Find all PDB files to process
    pdb_files = list(config.raw_data_dir.glob('*.pdb'))
    if not pdb_files:
        logging.error(f"No PDB files found in {config.raw_data_dir}. Exiting.")
        return
        
    logging.info(f"Found {len(pdb_files)} PDB files to process.")

    # Process files in parallel
    with concurrent.futures.ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        # Create a map of futures to pdb_files for progress tracking
        future_to_pdb = {executor.submit(process_single_pdb, pdb, config): pdb for pdb in pdb_files}
        
        with tqdm(total=len(pdb_files), desc="Processing PDBs") as pbar:
            for future in concurrent.futures.as_completed(future_to_pdb):
                pdb_file = future_to_pdb[future]
                base_name = pdb_file.stem
                try:
                    status, logs, _ = future.result()
                    if status == "FAILURE":
                        pbar.set_postfix_str(f"{base_name}: FAILURE")
                        logging.error(f"Failed to process {base_name}. Final error: {logs[-1] if logs else 'Unknown'}")
                    elif logs: # Success but with sub-task failures
                        pbar.set_postfix_str(f"{base_name}: SUCCESS with warnings")
                        logging.warning(f"Successfully processed {base_name} with {len(logs)} non-critical failure(s): {logs}")
                    else: # Clean success
                        pbar.set_postfix_str(f"{base_name}: SUCCESS")
                except Exception as exc:
                    pbar.set_postfix_str(f"{base_name}: UNHANDLED EXCEPTION")
                    logging.critical(f"A worker process for {base_name} crashed: {exc}", exc_info=True)
                pbar.update(1)

    logging.info("Batch processing complete.")

if __name__ == "__main__":
    main()
