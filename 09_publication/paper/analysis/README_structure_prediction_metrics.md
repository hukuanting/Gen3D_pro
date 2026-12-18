# Structure Prediction Interface Metrics

Input: AlphaFold Server mmCIF files matching `paper_*/fold_*_model_*.cif`, paired
with `summary_confidences_*.json` and `full_data_*.json`.

Metrics:
- Heavy-atom contacts: residue pairs with any heavy atom distance <= 5 A.
- Potential hydrogen bonds: donor/acceptor heavy atom distance <= 3.5 A. AlphaFold Server outputs do not contain hydrogens, so these are geometry-screened potential H-bonds without D-H-A angle filtering.
- Salt bridges / ionic contacts: Lys/Arg/His side-chain N atoms to Asp/Glu side-chain O atoms or DNA phosphate O atoms within <= 4 A.
- SASA and buried SASA: Shrake-Rupley SASA with probe radius 1.4 A and 200 surface points per atom. Protein-DNA buried SASA = SASA(protein alone) + SASA(DNA alone) - SASA(protein+DNA complex); interface area = buried SASA / 2.
- Confidence: `iptm`, `ptm`, `ranking_score`, `fraction_disordered`, `has_clash`, PAE, contact probabilities, and atom pLDDT are copied or summarized from AlphaFold Server JSON outputs.

Primary table: `structure_prediction_metrics_top_models.csv` selects the highest
`ranking_score` model for each `paper_*` job. `structure_prediction_metrics_all_models.csv`
keeps all five models per job for uncertainty/rank comparison.

References for methods:
- Abramson J. et al. Accurate structure prediction of biomolecular interactions with AlphaFold 3. Nature 630, 493-500 (2024).
- Lee B. and Richards F.M. The interpretation of protein structures: estimation of static accessibility. J Mol Biol 55, 379-400 (1971).
- Shrake A. and Rupley J.A. Environment and exposure to solvent of protein atoms. J Mol Biol 79, 351-371 (1973).
- Mitternacht S. FreeSASA: An open source C library for solvent accessible surface area calculations. F1000Research 5, 189 (2016).
