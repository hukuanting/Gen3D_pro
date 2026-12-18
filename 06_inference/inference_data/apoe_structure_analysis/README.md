# ApoE4–aptamer structural comparison

This reproducible analysis asks a narrow question: in the structural models, is aptamer-bound ApoE4 (chain `A`) closer by Cα RMSD to the supplied ApoE3 reference or the supplied free ApoE4 reference?

Run from this directory:

```powershell
python .\apoe_structure_analysis\analyze_apoe_aptamer.py
```

Outputs are written to `apoe_structure_analysis/results/`:

- `summary.csv`: main comparison; a positive `normalized_e3_preference` means closer to ApoE3.
- `residue_ca_deviations.csv`: post-superposition residue-level deviations.
- `aptamer_contacts.csv`: protein residues within 4.5 Å of DNA/RNA aptamer heavy atoms.
- `global_ca_rmsd.png` and `residue_ca_deviations.png`: figures.
- `report.md`: concise interpretation, including the required uncertainty boundary.

## Assumptions and scope

- All models use protein chain `A`; the script automatically selects the nucleotide-rich aptamer chain.
- The comparison is restricted to residues 22–165, which are present in every input. The complex models have residues 1–165, while both reference structures start at residue 22.
- ApoE3 and ApoE4 differ at residue 112 (Cys/Arg); this expected isoform difference is retained in the structural comparison and recorded in `analysis_metadata.json`.
- The score uses a rigid Kabsch superposition followed by Cα RMSD. It is insensitive to absolute coordinate frames and directly measures global structural similarity in the shared region.
- `mean_ca_confidence_shared_region` is reported from the complex mmCIF Cα B-factor field. In prediction files this is often pLDDT, but confirm this from the model-generation provenance before treating it as confidence.

## Scientific interpretation

A static-model proximity result is a hypothesis generator, not evidence that an aptamer is a structural-correction drug. Required follow-up includes independent complex predictions/MD ensembles, binding Kd and kinetics, and disease-relevant ApoE4 functional rescue experiments. The supplied references are deposited isolated protein structures, whereas the complexes are predicted models, so method and experimental-condition differences can confound any apparent correction.
