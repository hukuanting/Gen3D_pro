#!/usr/bin/env python
"""
Protein-nucleic-acid interface report for PDB/mmCIF complexes.

This is a deterministic structural proxy, not a replacement for affinity
measurement or MD free-energy calculation. It scores tightness from interface
contacts, hydrogen-bond-like pairs, charged phosphate contacts, and buried SASA.
"""

from __future__ import annotations

import argparse
import copy
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from Bio.PDB import MMCIFParser, PDBParser, NeighborSearch
from Bio.PDB.Atom import Atom
from Bio.PDB.Residue import Residue
from Bio.PDB.SASA import ShrakeRupley


PROTEIN_RES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE", "SEC", "PYL", "HID", "HIE", "HIP",
}
NUCLEIC_RES = {
    "A", "C", "G", "U", "T", "DA", "DC", "DG", "DT", "DU",
    "ADE", "CYT", "GUA", "URA", "THY",
}
WATER_RES = {"HOH", "WAT", "DOD"}
BASIC_RES = {"ARG", "LYS", "HIS", "HIP"}
PHOSPHATE_O = {"OP1", "OP2", "O1P", "O2P", "O3P", "OP3"}


@dataclass(frozen=True)
class Pair:
    protein_residue: str
    nucleic_residue: str
    protein_atom: str
    nucleic_atom: str
    distance_a: float


def residue_label(res: Residue) -> str:
    chain_id = res.get_parent().id
    hetflag, resseq, icode = res.id
    ins = icode.strip()
    suffix = f"{resseq}{ins}" if ins else str(resseq)
    return f"{chain_id}:{res.resname.strip()}:{suffix}"


def atom_key(atom: Atom) -> tuple:
    residue = atom.get_parent()
    chain = residue.get_parent()
    model = chain.get_parent()
    return (model.id, chain.id, residue.id, atom.name, atom.altloc)


def clean_element(atom: Atom) -> str:
    element = (atom.element or "").strip().upper()
    if element:
        return element
    return "".join(ch for ch in atom.name if ch.isalpha())[:1].upper()


def is_heavy_atom(atom: Atom) -> bool:
    return clean_element(atom) not in {"", "H", "D"}


def is_protein_residue(res: Residue) -> bool:
    return res.resname.strip().upper() in PROTEIN_RES and res.id[0] == " "


def is_nucleic_residue(res: Residue) -> bool:
    return res.resname.strip().upper() in NUCLEIC_RES and res.id[0] == " "


def parse_structure(path: Path):
    suffix = path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        return MMCIFParser(QUIET=True).get_structure(path.stem, str(path))
    if suffix in {".pdb", ".ent"}:
        return PDBParser(QUIET=True).get_structure(path.stem, str(path))
    raise ValueError(f"Unsupported structure format: {path.suffix}")


def atoms_from_residues(residues: Iterable[Residue]) -> list[Atom]:
    return [atom for res in residues for atom in res.get_atoms() if is_heavy_atom(atom)]


def selected_copy(structure, keep: set[tuple]):
    clone = copy.deepcopy(structure)
    for model in list(clone):
        for chain in list(model):
            for residue in list(chain):
                for atom in list(residue):
                    if atom_key(atom) not in keep:
                        residue.detach_child(atom.id)
                if not list(residue.get_atoms()):
                    chain.detach_child(residue.id)
            if not list(chain.get_residues()):
                model.detach_child(chain.id)
    return clone


def sasa_by_atom(structure) -> dict[tuple, float]:
    ShrakeRupley(n_points=100).compute(structure, level="A")
    return {atom_key(atom): float(getattr(atom, "sasa", 0.0)) for atom in structure.get_atoms()}


def contact_pairs(
    protein_atoms: list[Atom],
    nucleic_atoms: list[Atom],
    cutoff: float,
) -> list[Pair]:
    ns = NeighborSearch(protein_atoms + nucleic_atoms)
    nucleic_set = set(nucleic_atoms)
    pairs = []
    seen = set()
    for a1, a2 in ns.search_all(cutoff, level="A"):
        if (a1 in nucleic_set) == (a2 in nucleic_set):
            continue
        pa, na = (a2, a1) if a1 in nucleic_set else (a1, a2)
        key = (atom_key(pa), atom_key(na))
        if key in seen:
            continue
        seen.add(key)
        pairs.append(
            Pair(
                protein_residue=residue_label(pa.get_parent()),
                nucleic_residue=residue_label(na.get_parent()),
                protein_atom=pa.name.strip(),
                nucleic_atom=na.name.strip(),
                distance_a=round(float(pa - na), 3),
            )
        )
    return sorted(pairs, key=lambda p: p.distance_a)


def is_hbond_like(pair: Pair, protein_atom: Atom, nucleic_atom: Atom) -> bool:
    if pair.distance_a > 3.5:
        return False
    return clean_element(protein_atom) in {"N", "O", "S"} and clean_element(nucleic_atom) in {"N", "O"}


def classify_special_pairs(pairs: list[Pair], atom_map: dict[tuple, Atom]):
    hbonds, salt_bridges, phosphate_contacts = [], [], []
    for pair in pairs:
        p_atom = atom_map_by_label(atom_map, pair.protein_residue, pair.protein_atom)
        n_atom = atom_map_by_label(atom_map, pair.nucleic_residue, pair.nucleic_atom)
        if p_atom is None or n_atom is None:
            continue
        p_res = p_atom.get_parent().resname.strip().upper()
        if is_hbond_like(pair, p_atom, n_atom):
            hbonds.append(pair)
        if n_atom.name.strip().upper() in PHOSPHATE_O:
            phosphate_contacts.append(pair)
            if p_res in BASIC_RES and clean_element(p_atom) == "N" and pair.distance_a <= 4.0:
                salt_bridges.append(pair)
    return hbonds, salt_bridges, phosphate_contacts


def atom_map_by_label(atom_map: dict[tuple, Atom], res_label: str, atom_name: str) -> Atom | None:
    for atom in atom_map.values():
        if residue_label(atom.get_parent()) == res_label and atom.name.strip() == atom_name:
            return atom
    return None


def residue_summary(pairs: list[Pair]) -> list[dict]:
    by_res = defaultdict(list)
    for pair in pairs:
        by_res[pair.protein_residue].append(pair)
    rows = []
    for res, ps in by_res.items():
        nt_counter = Counter(p.nucleic_residue for p in ps)
        rows.append(
            {
                "protein_residue": res,
                "contact_atoms": len(ps),
                "unique_nucleic_residues": len(nt_counter),
                "min_distance_a": round(min(p.distance_a for p in ps), 3),
                "top_nucleic_residues": ", ".join(r for r, _ in nt_counter.most_common(4)),
            }
        )
    return sorted(rows, key=lambda r: (-r["contact_atoms"], r["min_distance_a"], r["protein_residue"]))


def parse_chain_filter(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def analyze(
    path: Path,
    contact_cutoff: float = 4.5,
    protein_chains: set[str] | None = None,
    nucleic_chains: set[str] | None = None,
) -> dict:
    structure = parse_structure(path)
    residues = [r for r in structure.get_residues() if r.resname.strip().upper() not in WATER_RES]
    protein_residues = [
        r for r in residues
        if is_protein_residue(r) and (protein_chains is None or r.get_parent().id in protein_chains)
    ]
    nucleic_residues = [
        r for r in residues
        if is_nucleic_residue(r) and (nucleic_chains is None or r.get_parent().id in nucleic_chains)
    ]
    if not protein_residues or not nucleic_residues:
        raise ValueError("Structure must contain at least one standard protein residue and one nucleic-acid residue.")

    protein_atoms = atoms_from_residues(protein_residues)
    nucleic_atoms = atoms_from_residues(nucleic_residues)
    atom_map = {atom_key(a): a for a in protein_atoms + nucleic_atoms}
    pairs = contact_pairs(protein_atoms, nucleic_atoms, contact_cutoff)
    hbonds, salt_bridges, phosphate_contacts = classify_special_pairs(pairs, atom_map)

    protein_keys = {atom_key(a) for a in protein_atoms}
    nucleic_keys = {atom_key(a) for a in nucleic_atoms}
    complex_sasa = sasa_by_atom(copy.deepcopy(structure))
    protein_sasa = sasa_by_atom(selected_copy(structure, protein_keys))
    nucleic_sasa = sasa_by_atom(selected_copy(structure, nucleic_keys))

    complex_interface_sasa = sum(complex_sasa.get(k, 0.0) for k in protein_keys | nucleic_keys)
    isolated_sasa = sum(protein_sasa.values()) + sum(nucleic_sasa.values())
    buried_sasa = max(0.0, (isolated_sasa - complex_interface_sasa) / 2.0)

    contact_res = residue_summary(pairs)
    unique_contact_res = len(contact_res)
    unique_nt_contact = len({p.nucleic_residue for p in pairs})
    contacts_per_nt = len(pairs) / max(1, unique_nt_contact)
    hbond_density = len(hbonds) / max(1, unique_contact_res)
    bsa_score = min(35.0, buried_sasa / 18.0)
    contact_score = min(30.0, unique_contact_res * 2.4 + contacts_per_nt * 1.2)
    hbond_score = min(20.0, len(hbonds) * 3.0 + hbond_density * 2.0)
    charge_score = min(15.0, len(salt_bridges) * 4.0 + len(phosphate_contacts) * 0.4)
    total_score = round(bsa_score + contact_score + hbond_score + charge_score, 1)

    return {
        "input": str(path),
        "chain_filter": {
            "protein_chains": sorted(protein_chains) if protein_chains else "auto_all_protein_chains",
            "nucleic_chains": sorted(nucleic_chains) if nucleic_chains else "auto_all_nucleic_chains",
        },
        "interface_score_0_100": total_score,
        "metrics": {
            "protein_residues": len(protein_residues),
            "nucleic_residues": len(nucleic_residues),
            "interface_contact_pairs": len(pairs),
            "contact_protein_residues": unique_contact_res,
            "contact_nucleic_residues": unique_nt_contact,
            "hbond_like_pairs": len(hbonds),
            "basic_phosphate_salt_bridges": len(salt_bridges),
            "phosphate_contacts": len(phosphate_contacts),
            "buried_sasa_a2_approx": round(buried_sasa, 1),
            "min_interface_distance_a": round(min((p.distance_a for p in pairs), default=math.nan), 3),
        },
        "score_components": {
            "buried_sasa": round(bsa_score, 1),
            "contact_network": round(contact_score, 1),
            "hydrogen_bonding": round(hbond_score, 1),
            "charged_phosphate_contacts": round(charge_score, 1),
        },
        "top_contact_residues": contact_res[:25],
        "top_hbond_like_pairs": [asdict(p) for p in hbonds[:25]],
        "top_salt_bridges": [asdict(p) for p in salt_bridges[:25]],
        "warnings": [
            "Hydrogen bonds are distance-based heavy-atom proxies; hydrogen positions and angles are not required.",
            "Buried SASA is approximate and depends on structure completeness, alternate locations, and missing atoms.",
            "The score is calibrated for ranking/triage, not for reporting Kd or DeltaG.",
        ],
    }


def write_markdown(report: dict, out: Path) -> None:
    out.write_text(format_markdown(report), encoding="utf-8")


def format_markdown(report: dict) -> str:
    m = report["metrics"]
    lines = [
        "# Protein-Nucleic Binding Report",
        "",
        f"- Input: `{report['input']}`",
        f"- Protein chains: `{report['chain_filter']['protein_chains']}`",
        f"- Nucleic chains: `{report['chain_filter']['nucleic_chains']}`",
        f"- Interface score: **{report['interface_score_0_100']} / 100**",
        "",
        "## Core Metrics",
        "",
        f"- Interface contact pairs: {m['interface_contact_pairs']}",
        f"- Contact protein residues: {m['contact_protein_residues']}",
        f"- Contact nucleic residues: {m['contact_nucleic_residues']}",
        f"- H-bond-like pairs: {m['hbond_like_pairs']}",
        f"- Basic-phosphate salt bridges: {m['basic_phosphate_salt_bridges']}",
        f"- Phosphate contacts: {m['phosphate_contacts']}",
        f"- Approx. buried SASA: {m['buried_sasa_a2_approx']} A^2",
        f"- Minimum interface distance: {m['min_interface_distance_a']} A",
        "",
        "## Score Components",
        "",
    ]
    lines += [f"- {k}: {v}" for k, v in report["score_components"].items()]
    lines += ["", "## Top Contact Residues", ""]
    if report["top_contact_residues"]:
        lines += ["| Protein residue | Contact atoms | Nucleic residues | Min dist (A) | Top nucleic residues |"]
        lines += ["|---|---:|---:|---:|---|"]
        for row in report["top_contact_residues"]:
            lines.append(
                f"| {row['protein_residue']} | {row['contact_atoms']} | "
                f"{row['unique_nucleic_residues']} | {row['min_distance_a']} | "
                f"{row['top_nucleic_residues']} |"
            )
    else:
        lines.append("No interface contacts under cutoff.")
    lines += ["", "## Top H-Bond-Like Pairs", ""]
    for pair in report["top_hbond_like_pairs"][:15]:
        lines.append(
            f"- {pair['protein_residue']}:{pair['protein_atom']} -- "
            f"{pair['nucleic_residue']}:{pair['nucleic_atom']} = {pair['distance_a']} A"
        )
    lines += ["", "## Caveats", ""]
    lines += [f"- {w}" for w in report["warnings"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Report protein-nucleic-acid interface tightness from PDB/mmCIF.")
    parser.add_argument("structure", type=Path, help="Input .pdb/.cif/.mmcif complex structure.")
    parser.add_argument("--out", type=Path, default=None, help="Optional Markdown output path. If omitted, prints only to terminal.")
    parser.add_argument("--contact_cutoff", type=float, default=4.5, help="Heavy-atom contact cutoff in Angstrom.")
    parser.add_argument("--protein_chains", default=None, help="Comma-separated protein chain IDs to include, e.g. A,B.")
    parser.add_argument("--nucleic_chains", default=None, help="Comma-separated nucleic-acid chain IDs to include, e.g. P,Q.")
    args = parser.parse_args()

    report = analyze(
        args.structure,
        contact_cutoff=args.contact_cutoff,
        protein_chains=parse_chain_filter(args.protein_chains),
        nucleic_chains=parse_chain_filter(args.nucleic_chains),
    )
    text = format_markdown(report)
    print(text)
    if args.out:
        write_markdown(report, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
