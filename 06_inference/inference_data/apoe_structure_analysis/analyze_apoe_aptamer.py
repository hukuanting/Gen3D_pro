"""Compare aptamer-bound ApoE4 structures with ApoE3 and free ApoE4.

The comparison is deliberately restricted to residues 22--165, the region
present in every supplied structure.  It is a structural-screening analysis,
not a binding-affinity or cellular-efficacy assay.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, is_aa


COMMON_START = 22
COMMON_END = 165
CONTACT_CUTOFF_ANGSTROM = 4.5
NUCLEOTIDE_NAMES = {"DA", "DC", "DG", "DT", "A", "C", "G", "U", "DU"}


@dataclass(frozen=True)
class StructureData:
    name: str
    path: Path
    model: object


def load_structure(path: Path) -> StructureData:
    """Load the first model from an mmCIF structure."""
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(path.stem, str(path))
    return StructureData(path.stem, path, structure[0])


def protein_residues(structure: StructureData, chain_id: str) -> dict[int, object]:
    """Return standard amino-acid residues indexed by author residue number."""
    if chain_id not in structure.model:
        raise ValueError(f"{structure.path.name}: protein chain {chain_id!r} was not found")
    residues: dict[int, object] = {}
    for residue in structure.model[chain_id]:
        if is_aa(residue, standard=True) and residue.id[0] == " ":
            number = residue.id[1]
            if number in residues:
                raise ValueError(f"{structure.path.name}: duplicate protein residue {number}")
            residues[number] = residue
    return residues


def common_ca_coordinates(
    mobile: dict[int, object], reference: dict[int, object], start: int = COMMON_START, end: int = COMMON_END
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Extract matched C-alpha coordinates and validate residue identities."""
    mobile_xyz: list[np.ndarray] = []
    reference_xyz: list[np.ndarray] = []
    residue_numbers: list[int] = []
    for number in range(start, end + 1):
        if number not in mobile or number not in reference:
            raise ValueError(f"Missing common residue {number}")
        # ApoE3 and ApoE4 intentionally differ at residue 112 (Cys/Arg).
        # Structural comparison remains meaningful at that C-alpha position;
        # identity differences are reported separately in the metadata.
        if "CA" not in mobile[number] or "CA" not in reference[number]:
            raise ValueError(f"Missing C-alpha atom at residue {number}")
        mobile_xyz.append(mobile[number]["CA"].coord.astype(float))
        reference_xyz.append(reference[number]["CA"].coord.astype(float))
        residue_numbers.append(number)
    return np.array(mobile_xyz), np.array(reference_xyz), residue_numbers


def kabsch_align(mobile: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, float]:
    """Rigidly align row-vector coordinates and return aligned coordinates and RMSD."""
    if mobile.shape != reference.shape or mobile.ndim != 2 or mobile.shape[0] < 3:
        raise ValueError("Kabsch alignment requires equal Nx3 arrays with N >= 3")
    mobile_center = mobile.mean(axis=0)
    reference_center = reference.mean(axis=0)
    covariance = (mobile - mobile_center).T @ (reference - reference_center)
    left, _, right_t = np.linalg.svd(covariance)
    rotation = left @ right_t
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right_t
    aligned = (mobile - mobile_center) @ rotation + reference_center
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - reference) ** 2, axis=1))))
    return aligned, rmsd


def pairwise_ca_comparison(mobile: dict[int, object], reference: dict[int, object]) -> tuple[float, pd.DataFrame]:
    """Return global C-alpha RMSD plus post-superposition residue deviations."""
    mobile_xyz, reference_xyz, numbers = common_ca_coordinates(mobile, reference)
    aligned, rmsd = kabsch_align(mobile_xyz, reference_xyz)
    deviations = np.sqrt(np.sum((aligned - reference_xyz) ** 2, axis=1))
    return rmsd, pd.DataFrame({"residue_number": numbers, "ca_deviation_angstrom": deviations})


def infer_aptamer_chain(structure: StructureData) -> str:
    """Choose the chain containing the largest number of DNA/RNA nucleotide residues."""
    candidates: list[tuple[int, str]] = []
    for chain in structure.model:
        count = sum(residue.resname.strip().upper() in NUCLEOTIDE_NAMES for residue in chain)
        if count:
            candidates.append((count, chain.id))
    if not candidates:
        raise ValueError(f"{structure.path.name}: no nucleotide chain found")
    return max(candidates)[1]


def aptamer_contacts(structure: StructureData, protein_chain: str) -> pd.DataFrame:
    """Find protein residues within CONTACT_CUTOFF_ANGSTROM of the aptamer."""
    aptamer_chain = infer_aptamer_chain(structure)
    aptamer_atoms = [
        atom.coord.astype(float)
        for residue in structure.model[aptamer_chain]
        for atom in residue
        if atom.element.strip().upper() != "H"
    ]
    if not aptamer_atoms:
        raise ValueError(f"{structure.path.name}: aptamer chain {aptamer_chain} has no heavy atoms")
    aptamer_xyz = np.array(aptamer_atoms)
    rows = []
    for number, residue in protein_residues(structure, protein_chain).items():
        protein_xyz = np.array(
            [atom.coord.astype(float) for atom in residue if atom.element.strip().upper() != "H"]
        )
        if not len(protein_xyz):
            continue
        nearest = float(np.sqrt(((protein_xyz[:, None, :] - aptamer_xyz[None, :, :]) ** 2).sum(axis=2)).min())
        if nearest <= CONTACT_CUTOFF_ANGSTROM:
            rows.append(
                {
                    "complex": structure.name,
                    "aptamer_chain": aptamer_chain,
                    "residue_number": number,
                    "residue_name": residue.resname,
                    "minimum_heavy_atom_distance_angstrom": nearest,
                }
            )
    return pd.DataFrame(rows)


def mean_ca_confidence(residues: dict[int, object]) -> float:
    """Return mean C-alpha B-factor/pLDDT in the shared comparison region."""
    return float(np.mean([residues[n]["CA"].bfactor for n in range(COMMON_START, COMMON_END + 1)]))


def residue_identity_differences(first: dict[int, object], second: dict[int, object]) -> list[dict[str, object]]:
    """List sequence differences in the shared region without hiding known isoform changes."""
    return [
        {"residue_number": n, "first": first[n].resname, "second": second[n].resname}
        for n in range(COMMON_START, COMMON_END + 1)
        if first[n].resname != second[n].resname
    ]


def analyze(
    apoe3_path: Path, apoe4_path: Path, complex_paths: Iterable[Path], output_dir: Path, protein_chain: str = "A"
) -> pd.DataFrame:
    """Run the complete, deterministic structural comparison and write outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    apoe3 = load_structure(apoe3_path)
    apoe4 = load_structure(apoe4_path)
    e3_residues = protein_residues(apoe3, protein_chain)
    e4_residues = protein_residues(apoe4, protein_chain)
    baseline_rmsd, _ = pairwise_ca_comparison(e3_residues, e4_residues)
    if baseline_rmsd == 0:
        raise ValueError("ApoE3 and ApoE4 reference structures are identical after superposition")

    summaries = []
    all_residue_deviations = []
    all_contacts = []
    for complex_path in complex_paths:
        complex_structure = load_structure(complex_path)
        complex_residues = protein_residues(complex_structure, protein_chain)
        rmsd_e3, dev_e3 = pairwise_ca_comparison(complex_residues, e3_residues)
        rmsd_e4, dev_e4 = pairwise_ca_comparison(complex_residues, e4_residues)
        deviations = dev_e3.merge(dev_e4, on="residue_number", suffixes=("_to_apoe3", "_to_apoe4"))
        deviations.insert(0, "complex", complex_structure.name)
        deviations["e3_minus_e4_deviation_angstrom"] = (
            deviations["ca_deviation_angstrom_to_apoe3"] - deviations["ca_deviation_angstrom_to_apoe4"]
        )
        all_residue_deviations.append(deviations)
        contacts = aptamer_contacts(complex_structure, protein_chain)
        all_contacts.append(contacts)
        preference = (rmsd_e4 - rmsd_e3) / baseline_rmsd
        summaries.append(
            {
                "complex": complex_structure.name,
                "protein_chain": protein_chain,
                "aptamer_chain": infer_aptamer_chain(complex_structure),
                "common_residues": f"{COMMON_START}-{COMMON_END}",
                "n_common_ca": COMMON_END - COMMON_START + 1,
                "ca_rmsd_to_apoe3_angstrom": rmsd_e3,
                "ca_rmsd_to_free_apoe4_angstrom": rmsd_e4,
                "e3_minus_e4_rmsd_angstrom": rmsd_e3 - rmsd_e4,
                "normalized_e3_preference": preference,
                "interpretation": "more_E3_like" if preference > 0 else "more_free_E4_like",
                "mean_ca_confidence_shared_region": mean_ca_confidence(complex_residues),
                "contact_residue_count": len(contacts),
            }
        )

    summary = pd.DataFrame(summaries).sort_values("complex")
    residue_deviations = pd.concat(all_residue_deviations, ignore_index=True)
    contacts = pd.concat(all_contacts, ignore_index=True)
    summary.to_csv(output_dir / "summary.csv", index=False, float_format="%.5f")
    residue_deviations.to_csv(output_dir / "residue_ca_deviations.csv", index=False, float_format="%.5f")
    contacts.to_csv(output_dir / "aptamer_contacts.csv", index=False, float_format="%.5f")

    _plot_global_rmsd(summary, baseline_rmsd, output_dir / "global_ca_rmsd.png")
    _plot_residue_deviations(residue_deviations, output_dir / "residue_ca_deviations.png")
    metadata = {
        "metric": "C-alpha RMSD after independent Kabsch superposition",
        "comparison_region": f"{COMMON_START}-{COMMON_END}",
        "protein_chain": protein_chain,
        "contact_cutoff_angstrom": CONTACT_CUTOFF_ANGSTROM,
        "apoe3_vs_apoe4_residue_identity_differences": residue_identity_differences(e3_residues, e4_residues),
        "apoe3_vs_free_apoe4_ca_rmsd_angstrom": baseline_rmsd,
        "warning": "Structural proximity in static models is not evidence of binding affinity, cellular rescue, or therapeutic efficacy.",
    }
    (output_dir / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    _write_report(summary, baseline_rmsd, output_dir / "report.md")
    return summary


def _plot_global_rmsd(summary: pd.DataFrame, baseline: float, path: Path) -> None:
    ax = summary.set_index("complex")[["ca_rmsd_to_apoe3_angstrom", "ca_rmsd_to_free_apoe4_angstrom"]].plot.bar(
        figsize=(9, 5), color=["#4477AA", "#CC6677"]
    )
    ax.axhline(baseline, color="black", linestyle="--", linewidth=1, label="ApoE3 vs free ApoE4")
    ax.set_ylabel("Cα RMSD (Å)")
    ax.set_xlabel("")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def _plot_residue_deviations(deviations: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, sharey=True)
    for ax, (name, group) in zip(axes, deviations.groupby("complex", sort=True)):
        ax.plot(group["residue_number"], group["ca_deviation_angstrom_to_apoe3"], label="to ApoE3", color="#4477AA")
        ax.plot(group["residue_number"], group["ca_deviation_angstrom_to_apoe4"], label="to free ApoE4", color="#CC6677")
        ax.axvline(112, color="grey", linestyle=":", linewidth=1)
        ax.set_title(name)
        ax.set_ylabel("Cα deviation (Å)")
    axes[0].legend(frameon=False, ncol=2)
    axes[-1].set_xlabel("ApoE residue number")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def _write_report(summary: pd.DataFrame, baseline: float, path: Path) -> None:
    columns = [
        "complex",
        "ca_rmsd_to_apoe3_angstrom",
        "ca_rmsd_to_free_apoe4_angstrom",
        "normalized_e3_preference",
        "interpretation",
        "contact_residue_count",
    ]
    table = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in summary[columns].iterrows():
        values = [
            str(row["complex"]),
            f"{row['ca_rmsd_to_apoe3_angstrom']:.3f}",
            f"{row['ca_rmsd_to_free_apoe4_angstrom']:.3f}",
            f"{row['normalized_e3_preference']:.3f}",
            str(row["interpretation"]),
            str(int(row["contact_residue_count"])),
        ]
        table.append("| " + " | ".join(values) + " |")
    lines = [
        "# ApoE4 aptamer structural-screening result",
        "",
        f"Reference ApoE3 vs free ApoE4 CA RMSD (residues {COMMON_START}-{COMMON_END}): **{baseline:.3f} Angstrom**.",
        "",
        "A positive normalized E3 preference means the bound ApoE4 model is closer to ApoE3 than to free ApoE4; a negative value means the converse. This is a relative structural observation only.",
        "",
        *table,
        "",
        "## Interpretation boundary",
        "",
        "These inputs compare predicted aptamer-bound complexes with deposited isolated-protein structures. A closer RMSD cannot establish that an aptamer corrects ApoE4 biology. Confirm with replicate structural predictions or MD ensembles, binding affinity/kinetics, and a disease-relevant functional assay.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apoe3", type=Path, default=Path("ApoE3.cif"))
    parser.add_argument("--apoe4", type=Path, default=Path("ApoE4.cif"))
    parser.add_argument(
        "--complexes", type=Path, nargs="+", default=[Path(f"fold_apoe4_apt{i}_model_0.cif") for i in range(1, 4)]
    )
    parser.add_argument("--output-dir", type=Path, default=Path("apoe_structure_analysis/results"))
    parser.add_argument("--protein-chain", default="A")
    args = parser.parse_args()
    summary = analyze(args.apoe3, args.apoe4, args.complexes, args.output_dir, args.protein_chain)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
