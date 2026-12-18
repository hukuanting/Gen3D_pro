"""
calculate_pocket.py - protein pocket detection
Uses fpocket via Docker when available, otherwise local fpocket binary.
"""

import os
import subprocess
import shutil
import logging
from pathlib import Path
from typing import Union, Set
import pickle

logger = logging.getLogger(__name__)

__all__ = ["detect_pockets", "process_pdb_file", "process_directory"]


def _find_fpocket_exe() -> str:
    """Find a local fpocket executable (non-Docker)."""
    env_path = os.environ.get("FPOCKET_EXE", "").strip()
    if env_path:
        return env_path
    for name in ["fpocket", "fpocket.exe"]:
        p = shutil.which(name)
        if p:
            return p
    return ""


def run_fpocket_docker(pdb_file: Union[str, Path], output_dir: Union[str, Path]) -> bool:
    """Run fpocket via Docker."""
    try:
        pdb_path = Path(pdb_file).absolute()
        pdb_dir = pdb_path.parent
        pdb_name = pdb_path.name

        command = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{pdb_dir}:/data",
            "fpocket/fpocket",
            "fpocket",
            "-f",
            f"/data/{pdb_name}",
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode != 0:
            logger.error(f"fpocket (Docker) failed: {result.stderr}")
            return False

        base_name = pdb_path.stem
        fpocket_out = pdb_dir / f"{base_name}_out"
        if not fpocket_out.exists():
            logger.error(f"fpocket (Docker) output missing: {fpocket_out}")
            return False

        output_path = Path(output_dir) / base_name
        if output_path.exists():
            shutil.rmtree(output_path)
        shutil.move(str(fpocket_out), str(output_path))

        logger.info(f"fpocket (Docker) done: {output_path}")
        return True

    except subprocess.TimeoutExpired:
        logger.error(f"fpocket (Docker) timeout: {pdb_file}")
        return False
    except Exception as e:
        logger.error(f"fpocket (Docker) error: {e}")
        return False


def run_fpocket_local(pdb_file: Union[str, Path], output_dir: Union[str, Path]) -> bool:
    """Run local fpocket binary."""
    try:
        fpocket_exe = _find_fpocket_exe()
        if not fpocket_exe:
            logger.error("Local fpocket executable not found (FPOCKET_EXE or PATH).")
            return False

        pdb_path = Path(pdb_file).absolute()
        pdb_dir = pdb_path.parent
        pdb_name = pdb_path.name

        command = [fpocket_exe, "-f", str(pdb_name)]
        result = subprocess.run(
            command,
            cwd=str(pdb_dir),
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode != 0:
            logger.error(f"fpocket (local) failed: {result.stderr}")
            return False

        base_name = pdb_path.stem
        fpocket_out = pdb_dir / f"{base_name}_out"
        if not fpocket_out.exists():
            logger.error(f"fpocket (local) output missing: {fpocket_out}")
            return False

        output_path = Path(output_dir) / base_name
        if output_path.exists():
            shutil.rmtree(output_path)
        shutil.move(str(fpocket_out), str(output_path))

        logger.info(f"fpocket (local) done: {output_path}")
        return True

    except subprocess.TimeoutExpired:
        logger.error(f"fpocket (local) timeout: {pdb_file}")
        return False
    except Exception as e:
        logger.error(f"fpocket (local) error: {e}")
        return False


def parse_pocket_atoms(pocket_dir: Union[str, Path]) -> Set[int]:
    """Parse fpocket output to extract pocket atom serial numbers."""
    pocket_atoms: Set[int] = set()
    try:
        pocket_path = Path(pocket_dir)
        pockets_dir = pocket_path / "pockets"
        if not pockets_dir.exists():
            logger.warning(f"pockets dir missing: {pockets_dir}")
            return pocket_atoms

        for pocket_pdb in pockets_dir.glob("pocket*.pdb"):
            with open(pocket_pdb, "r") as f:
                for line in f:
                    if line.startswith(("ATOM", "HETATM")):
                        try:
                            atom_serial = int(line[6:11].strip())
                            pocket_atoms.add(atom_serial)
                        except (ValueError, IndexError):
                            continue
        logger.info(f"Detected {len(pocket_atoms)} pocket atoms")
        return pocket_atoms
    except Exception as e:
        logger.error(f"Parse pocket atoms error: {e}")
        return pocket_atoms


def detect_pockets(pdb_file: Union[str, Path], output_dir: Union[str, Path]) -> bool:
    """Detect pockets using fpocket (Docker preferred, fallback to local)."""
    pdb_path = Path(pdb_file)
    base_name = pdb_path.stem

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    pocket_result_dir = output_path / base_name
    if pocket_result_dir.exists():
        logger.debug(f"pocket output exists, skip: {pocket_result_dir}")
        return True

    docker_ok = False
    if shutil.which("docker"):
        docker_ok = run_fpocket_docker(pdb_file, output_dir)
    if not docker_ok:
        if not run_fpocket_local(pdb_file, output_dir):
            return False

    pocket_atoms = parse_pocket_atoms(pocket_result_dir)
    pocket_atoms_file = output_path / f"{base_name}_pocket_atoms.pkl"
    with open(pocket_atoms_file, "wb") as f:
        pickle.dump(pocket_atoms, f)

    logger.info(f"Pocket atoms saved: {pocket_atoms_file}")
    return True


def process_pdb_file(pdb_file: Union[str, Path], output_dir: Union[str, Path]) -> bool:
    try:
        return detect_pockets(pdb_file, output_dir)
    except Exception as e:
        logger.error(f"Process {pdb_file} failed: {e}")
        return False


def process_directory(input_dir: Union[str, Path], output_dir: Union[str, Path]) -> int:
    input_path = Path(input_dir)
    structure_files = sorted(list(input_path.glob("*.pdb")) + list(input_path.glob("*.cif")))
    if not structure_files:
        logger.warning(f"No PDB/CIF found in {input_dir}")
        return 0
    success_count = 0
    for structure_file in structure_files:
        if process_pdb_file(structure_file, output_dir):
            success_count += 1
    logger.info(f"Done: {success_count}/{len(structure_files)}")
    return success_count


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Detect protein pockets using fpocket")
    parser.add_argument("input", help="Input PDB file or directory")
    parser.add_argument("--output-dir", required=True, help="Output directory for pocket detection results")
    parser.add_argument("--dir", action="store_true", help="Process directory instead of single file")

    args = parser.parse_args()

    if args.dir:
        process_directory(args.input, args.output_dir)
    else:
        process_pdb_file(args.input, args.output_dir)
