import os
import argparse
import logging
import multiprocessing
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm
import warnings
import sys

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress OpenMM warnings
warnings.filterwarnings('ignore')

try:
    from openmm import app, LangevinMiddleIntegrator, Platform, unit
    from openmm.app import PDBFile, PDBxFile, ForceField, Simulation, NoCutoff, HBonds, Modeller
    HAS_OPENMM = True
except ImportError:
    HAS_OPENMM = False
    logger.error("OpenMM not installed.")

# Context manager to suppress stdout/stderr
class suppress_output:
    def __enter__(self):
        self._original_stdout = sys.stdout
        self._original_stderr = sys.stderr
        sys.stdout = open(os.devnull, 'w')
        sys.stderr = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stderr.close()
        sys.stdout = self._original_stdout
        sys.stderr = self._original_stderr

def minimize_protein(args):
    input_file, output_dir = args
    input_path = Path(input_file)
    
    # Determine format
    is_cif = input_path.suffix == '.cif'
    output_ext = '.cif' if is_cif else '.pdb'
    
    # Output filename: {id}_minimized.{ext}
    stem = input_path.stem.replace('_clean', '')
    output_file = output_dir / f"{stem}_minimized{output_ext}"
    
    if output_file.exists():
        return None
        
    if not HAS_OPENMM:
        return "OpenMM missing"

    try:
        with suppress_output():
            if is_cif:
                pdb = PDBxFile(str(input_path))
            else:
                pdb = PDBFile(str(input_path))
            
            # ForceField
            forcefield = ForceField('amber14/protein.ff14SB.xml', 'amber14/tip3p.xml')
            
            # STRATEGY: Strip and Re-add Hydrogens
            # This ensures the protonation state matches the forcefield exactly
            modeller = Modeller(pdb.topology, pdb.positions)
            
            # 1. Delete existing hydrogens
            to_delete = [atom for atom in modeller.topology.atoms() if atom.element.symbol == 'H']
            modeller.delete(to_delete)
            
            # 2. Add hydrogens (pH 7.0)
            modeller.addHydrogens(forcefield, pH=7.0)
            
            # Create System using Modeller's topology/positions
            system = forcefield.createSystem(
                modeller.topology,
                nonbondedMethod=app.CutoffNonPeriodic,
                nonbondedCutoff=1.0 * unit.nanometers,
                constraints=HBonds,
                rigidWater=True
            )
            
            # Integrator
            integrator = LangevinMiddleIntegrator(
                300 * unit.kelvin,
                1.0 / unit.picosecond,
                0.002 * unit.picoseconds
            )
            
            # Platform
            try:
                platform = Platform.getPlatformByName('CUDA')
                props = {'CudaPrecision': 'mixed'}
            except:
                platform = Platform.getPlatformByName('CPU')
                props = {}
                
            simulation = Simulation(modeller.topology, system, integrator, platform, props)
            simulation.context.setPositions(modeller.positions)
            
            # Minimize
            simulation.minimizeEnergy(maxIterations=200, tolerance=100.0)
            simulation.minimizeEnergy(maxIterations=300, tolerance=10.0)
            
            # Save
            state = simulation.context.getState(getPositions=True)
            with open(output_file, 'w') as f:
                if is_cif:
                    PDBxFile.writeFile(modeller.topology, state.getPositions(), f, keepIds=True)
                else:
                    PDBFile.writeFile(modeller.topology, state.getPositions(), f, keepIds=True)
            
        return None

    except Exception as e:
        return f"Error {input_path.name}: {e}"

def main():
    parser = argparse.ArgumentParser(description='02_minimized: Energy minimize full protein structures')
    parser.add_argument('--input_dir', required=True, help='Directory containing _clean files')
    parser.add_argument('--output_dir', required=True, help='Output directory for minimized proteins')
    parser.add_argument('--workers', type=int, default=4, help='Number of workers')
    
    args = parser.parse_args()
    
    input_path = Path(args.input_dir)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Collect files (pdb and cif)
    files = list(input_path.glob('*_clean.pdb')) + list(input_path.glob('*_clean.cif'))
    logger.info(f"Found {len(files)} clean files")
    
    task_args = [(f, output_path) for f in files]
    
    success_count = 0
    error_count = 0
    
    with Pool(args.workers) as pool:
        for result in tqdm(pool.imap_unordered(minimize_protein, task_args), total=len(files)):
            if result is None:
                success_count += 1
            else:
                error_count += 1
                logger.warning(result)
                
    logger.info(f"Minimization complete. Success: {success_count}, Errors: {error_count}")

if __name__ == '__main__':
    main()
