# Gen3D_pro

PDB complex download scripts (Python 3.9+, stdlib only; `truststore` optional for Windows TLS issues).

```
pip install -r requirements.txt
python scripts/download/download_pdb_complexes.py --types all --out data/complexes_by_type
```

Types: `protein_protein`, `protein_rna`, `protein_dna`, `protein_dna_rna`. Resumable; writes `ids.txt` and `manifest.csv` per type. See `--help`.

`check_pdb_downloads.py` compares a CSV ID list against downloaded files and reports missing/extra files.

Data is not tracked (see .gitignore).
