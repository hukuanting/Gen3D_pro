# Affinity-Related Interface Metrics

Scope:
- Candidate structures: `paper_1` to `paper_6`, model 0 only.
- Controls: `hd1_ans.cif` for `paper_1-3`; `hd22_ans.cif` for `paper_4-6`.
- AlphaFold confidence metrics are intentionally excluded.

Affinity-related proxy metrics:
- `contacts_5A`: protein-DNA residue contact pairs within 5 A.
- `contacts_per_nt`: contacts normalized by parsed nucleic-acid residue count.
- `potential_hbonds_3p5A`: donor/acceptor heavy-atom pairs within 3.5 A. These are potential H-bonds because hydrogens/angles are not required.
- `salt_bridges_4A`: Lys/Arg/His side-chain N atoms to DNA phosphate O atoms within 4 A.
- `buried_sasa_A2`: SASA(protein alone) + SASA(DNA alone) - SASA(complex), using Shrake-Rupley with probe radius 1.4 A and 200 points/atom.
- `interface_area_A2`: buried SASA / 2.
- `min_interface_distance_A`: closest protein-DNA heavy-atom distance. Very short values (<~1.2 A) may indicate steric clashes and should not be interpreted as stronger affinity.

Interpretation:
Higher contacts, potential H-bonds, salt bridges, and buried SASA generally support a more extensive/stable interface, but they are not absolute Kd values. Use them as relative affinity/stability proxies under the same calculation protocol.

Note:
`hd1_ans.cif` contains a modified DNA residue `QCK`; it is treated as a nucleic-acid residue for contact and SASA calculations.
Water molecules, isolated ions, and non-polymer ligands are excluded from protein-DNA interface SASA/contact definitions.
