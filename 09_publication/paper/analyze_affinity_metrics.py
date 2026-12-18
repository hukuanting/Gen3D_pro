#!/usr/bin/env python
"""Create a concise affinity-proxy table with HD1/HD22 controls.

This report intentionally excludes AlphaFold confidence metrics. The outputs are
geometry-based interface proxies related to binding affinity/stability.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from Bio.PDB import MMCIFParser

from analyze_af_structures import (
    atom_records,
    chain_categories,
    hydrogen_bond_rows,
    residue_contact_rows,
    residue_counts,
    round_float,
    salt_bridge_rows,
    sasa_metrics,
)


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    role: str
    control_group: str
    applicable_papers: str
    cif_path: Path
    display_order: int


def default_cases(input_dir: Path) -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    for idx in [1, 2, 3]:
        paper_id = f"paper_{idx}"
        cases.append(
            CaseSpec(
                case_id=paper_id,
                role="candidate",
                control_group="HD1",
                applicable_papers=paper_id,
                cif_path=input_dir / paper_id / f"fold_{paper_id}_model_0.cif",
                display_order=idx,
            )
        )
    cases.append(
        CaseSpec(
            case_id="HD1_control",
            role="control",
            control_group="HD1",
            applicable_papers="paper_1;paper_2;paper_3",
            cif_path=input_dir / "hd1_ans.cif",
            display_order=4,
        )
    )
    for idx in [4, 5, 6]:
        paper_id = f"paper_{idx}"
        cases.append(
            CaseSpec(
                case_id=paper_id,
                role="candidate",
                control_group="HD22",
                applicable_papers=paper_id,
                cif_path=input_dir / paper_id / f"fold_{paper_id}_model_0.cif",
                display_order=idx + 1,
            )
        )
    cases.append(
        CaseSpec(
            case_id="HD22_control",
            role="control",
            control_group="HD22",
            applicable_papers="paper_4;paper_5;paper_6",
            cif_path=input_dir / "hd22_ans.cif",
            display_order=8,
        )
    )
    return cases


def analyze_case(case: CaseSpec, args: argparse.Namespace) -> dict:
    if not case.cif_path.exists():
        raise FileNotFoundError(case.cif_path)

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(case.case_id, str(case.cif_path))
    model = next(structure.get_models())
    records = atom_records(model)
    categories = chain_categories(records)
    counts = residue_counts(records)

    proteins = [rec for rec in records if rec.category == "protein"]
    nucleic_acids = [rec for rec in records if rec.category == "nucleic_acid"]
    protein_chains = sorted({chain for chain, cat in categories.items() if cat == "protein"})
    dna_chains = sorted({chain for chain, cat in categories.items() if cat == "nucleic_acid"})

    _, contact_stats = residue_contact_rows(
        case.case_id,
        0,
        "protein_dna",
        "protein",
        proteins,
        "dna",
        nucleic_acids,
        args.contact_cutoff,
    )
    _, hbond_stats = hydrogen_bond_rows(
        case.case_id,
        0,
        "protein_dna",
        proteins,
        nucleic_acids,
        args.hbond_cutoff,
    )
    _, salt_stats = salt_bridge_rows(
        case.case_id,
        0,
        "protein_dna",
        proteins,
        nucleic_acids,
        args.salt_bridge_cutoff,
    )
    sasa_stats = sasa_metrics(structure, args.sasa_points, args.sasa_probe_radius)

    dna_nt = counts.get("nucleic_acid", 0)
    contacts = contact_stats.get("protein_dna_residue_contact_pairs_5A", 0)
    buried_sasa = sasa_stats.get("protein_dna_buried_sasa_A2")

    row = {
        "case_id": case.case_id,
        "role": case.role,
        "control_group": case.control_group,
        "applicable_papers": case.applicable_papers,
        "cif_file": str(case.cif_path),
        "protein_chains": ",".join(protein_chains),
        "dna_chains": ",".join(dna_chains),
        "protein_residue_count": counts.get("protein", 0),
        "dna_nt": dna_nt,
        "contacts_5A": contacts,
        "contacts_per_nt": round_float(contacts / dna_nt, 3) if dna_nt else None,
        "potential_hbonds_3p5A": hbond_stats.get(
            "protein_dna_potential_hbond_atom_pairs_3.5A", 0
        ),
        "salt_bridges_4A": salt_stats.get("protein_dna_salt_bridge_atom_pairs_4A", 0),
        "buried_sasa_A2": buried_sasa,
        "interface_area_A2": sasa_stats.get("protein_dna_interface_area_A2"),
        "buried_sasa_per_nt_A2": round_float(buried_sasa / dna_nt, 2)
        if dna_nt and buried_sasa is not None
        else None,
        "min_interface_distance_A": contact_stats.get("protein_dna_min_distance_A"),
        "display_order": case.display_order,
    }
    return row


def write_latex_table(df: pd.DataFrame, output_dir: Path) -> None:
    table = df[
        [
            "case_id",
            "role",
            "control_group",
            "dna_nt",
            "contacts_5A",
            "contacts_per_nt",
            "potential_hbonds_3p5A",
            "salt_bridges_4A",
            "buried_sasa_A2",
            "interface_area_A2",
            "min_interface_distance_A",
        ]
    ].copy()
    table = table.rename(
        columns={
            "case_id": "Case",
            "role": "Role",
            "control_group": "Control",
            "dna_nt": "DNA nt",
            "contacts_5A": "Contacts",
            "contacts_per_nt": "Contacts/nt",
            "potential_hbonds_3p5A": "Pot. H-bonds",
            "salt_bridges_4A": "Salt bridges",
            "buried_sasa_A2": "Buried SASA (\\AA$^2$)",
            "interface_area_A2": "Interface area (\\AA$^2$)",
            "min_interface_distance_A": "Min dist. (\\AA)",
        }
    )

    def fmt(value) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value).replace("_", "\\_")

    headers = list(table.columns)
    align = "lll" + "r" * (len(headers) - 3)
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\hline"]
    lines.append(" & ".join(headers) + " \\\\")
    lines.append("\\hline")
    for _, row in table.iterrows():
        lines.append(" & ".join(fmt(row[col]) for col in headers) + " \\\\")
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    content = "\n".join(lines)
    wrapped = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{Affinity-related protein--aptamer interface metrics with HD1/HD22 controls.}\n"
        "\\label{tab:affinity_interface_metrics_controls}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        + content
        + "\n}\n"
        "\\end{table}\n"
    )
    (output_dir / "affinity_metrics_with_controls_table.tex").write_text(
        wrapped, encoding="utf-8"
    )


def write_readme(output_dir: Path, args: argparse.Namespace) -> None:
    readme = f"""# Affinity-Related Interface Metrics

Scope:
- Candidate structures: `paper_1` to `paper_6`, model 0 only.
- Controls: `hd1_ans.cif` for `paper_1-3`; `hd22_ans.cif` for `paper_4-6`.
- AlphaFold confidence metrics are intentionally excluded.

Affinity-related proxy metrics:
- `contacts_5A`: protein-DNA residue contact pairs within {args.contact_cutoff:g} A.
- `contacts_per_nt`: contacts normalized by parsed nucleic-acid residue count.
- `potential_hbonds_3p5A`: donor/acceptor heavy-atom pairs within {args.hbond_cutoff:g} A. These are potential H-bonds because hydrogens/angles are not required.
- `salt_bridges_4A`: Lys/Arg/His side-chain N atoms to DNA phosphate O atoms within {args.salt_bridge_cutoff:g} A.
- `buried_sasa_A2`: SASA(protein alone) + SASA(DNA alone) - SASA(complex), using Shrake-Rupley with probe radius {args.sasa_probe_radius:g} A and {args.sasa_points} points/atom.
- `interface_area_A2`: buried SASA / 2.
- `min_interface_distance_A`: closest protein-DNA heavy-atom distance. Very short values (<~1.2 A) may indicate steric clashes and should not be interpreted as stronger affinity.

Interpretation:
Higher contacts, potential H-bonds, salt bridges, and buried SASA generally support a more extensive/stable interface, but they are not absolute Kd values. Use them as relative affinity/stability proxies under the same calculation protocol.

Note:
`hd1_ans.cif` contains a modified DNA residue `QCK`; it is treated as a nucleic-acid residue for contact and SASA calculations.
Water molecules, isolated ions, and non-polymer ligands are excluded from protein-DNA interface SASA/contact definitions.
"""
    (output_dir / "README_affinity_metrics.md").write_text(readme, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate concise affinity-related interface metrics for model_0 structures and HD1/HD22 controls."
    )
    parser.add_argument("--input", type=Path, default=Path("09_publication/paper"))
    parser.add_argument("--output", type=Path, default=Path("09_publication/paper") / "affinity_analysis")
    parser.add_argument("--contact-cutoff", type=float, default=5.0)
    parser.add_argument("--hbond-cutoff", type=float, default=3.5)
    parser.add_argument("--salt-bridge-cutoff", type=float, default=4.0)
    parser.add_argument("--sasa-probe-radius", type=float, default=1.4)
    parser.add_argument("--sasa-points", type=int, default=200)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in default_cases(args.input):
        print(f"Analyzing {case.case_id}: {case.cif_path}")
        rows.append(analyze_case(case, args))

    df = pd.DataFrame(rows).sort_values("display_order").drop(columns=["display_order"])
    csv_path = args.output / "affinity_metrics_with_controls.csv"
    xlsx_path = args.output / "affinity_metrics_with_controls.xlsx"
    df.to_csv(csv_path, index=False)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="affinity_metrics", index=False)
    write_latex_table(df, args.output)
    write_readme(args.output, args)
    print(f"Wrote {csv_path}")
    print(f"Wrote {xlsx_path}")
    print(f"Wrote {args.output / 'affinity_metrics_with_controls_table.tex'}")


if __name__ == "__main__":
    main()
