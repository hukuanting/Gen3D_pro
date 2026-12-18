# Structure Prediction Interface Metrics

Input: AlphaFold Server mmCIF files matching `paper_*/fold_*_model_*.cif`, paired
with `summary_confidences_*.json` and `full_data_*.json`.

Metrics:
- Heavy-atom contacts: residue pairs with any heavy atom distance <= 5 A.
- Potential hydrogen bonds: donor/acceptor heavy atom distance <= 3.5 A. AlphaFold Server outputs do not contain hydrogens, so these are geometry-screened potential H-bonds without D-H-A angle filtering.
- Salt bridges / ionic contacts: Lys/Arg/His side-chain N atoms to Asp/Glu side-chain O atoms or DNA phosphate O atoms within <= 4 A.
- SASA and buried SASA: Shrake-Rupley SASA with probe radius 1.4 A and 20 surface points per atom. Protein-DNA buried SASA = SASA(protein alone) + SASA(DNA alone) - SASA(protein+DNA complex); interface area = buried SASA / 2.
- Confidence: `iptm`, `ptm`, `ranking_score`, `fraction_disordered`, `has_clash`, PAE, contact probabilities, and atom pLDDT are copied or summarized from AlphaFold Server JSON outputs.

Primary table: `structure_prediction_metrics_top_models.csv` selects the highest
`ranking_score` model for each `paper_*` job. `structure_prediction_metrics_all_models.csv`
keeps all five models per job for uncertainty/rank comparison.
