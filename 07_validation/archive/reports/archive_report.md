# Raw archive acceptance

Generated 2026-12-14T16:46:34+00:00. Result: **PASS**.

| Dataset | Files | Expected | GB | ok | warning | failed | Full parse ok / failed / skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy_dna | 9394 | - | 16.85 | 9390 | 0 | 4 | 250 / 0 / 0 |
| protein_dna | 9260 | 9260 | 3.46 | 9259 | 1 | 0 | 273 / 0 / 0 |
| protein_rna | 6550 | 6550 | 14.29 | 6550 | 0 | 0 | 251 / 0 / 0 |
| protein_protein | 57176 | 57176 | 28.25 | 57134 | 42 | 0 | 453 / 0 / 1 |
| protein_dna_rna | 1704 | 1704 | 1.63 | 1703 | 1 | 0 | 250 / 0 / 0 |

## Failed checks

- legacy_dna: no failed or missing file

## Entries present in two datasets

- legacy_dna / protein_dna: 8044 entries, 7342 with identical content
- legacy_dna / protein_dna_rna: 1338 entries, 1194 with identical content
- legacy_dna / protein_rna: 6 entries, 0 with identical content

## Files with errors or warnings

- legacy_dna TEMP_8HNI (failed): invalid_id: file name 'TEMP_8HNI' is not a PDB ID; id_mismatch: file TEMP_8HNI; data block '8HNI'; _entry.id '8HNI'
- legacy_dna TEMP_7YI5 (failed): invalid_id: file name 'TEMP_7YI5' is not a PDB ID; id_mismatch: file TEMP_7YI5; data block '7YI5'; _entry.id '7YI5'
- legacy_dna TEMP_7SU3 (failed): invalid_id: file name 'TEMP_7SU3' is not a PDB ID; id_mismatch: file TEMP_7SU3; data block '7SU3'; _entry.id '7SU3'
- legacy_dna TEMP_8XAX (failed): invalid_id: file name 'TEMP_8XAX' is not a PDB ID; id_mismatch: file TEMP_8XAX; data block '8XAX'; _entry.id '8XAX'; truncated: file ends with b'ATOM   39906 C  CB    . ILE M  2 251 ? 123.157 152.774 221.1'
- protein_dna 9A8W (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 8ZZL (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 8ZZ3 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 8ZZ1 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 8ZZK (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 8ZZ2 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 8ZZP (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A02 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A0E (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A01 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A05 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 8ZZQ (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 8ZZA (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A0T (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A16 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A15 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A17 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A19 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A0Z (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A1I (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A1J (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A12 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A11 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A10 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A2A (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A2B (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A2C (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A3S (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 8ZZB (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 8ZZC (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A8I (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A8P (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A8Q (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A8O (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A8U (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9AAA (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A8T (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A8M (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A1P (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A8K (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A25 (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A8N (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_protein 9A8L (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
- protein_dna_rna 9A0D (warning): coarse_grained: integrative model made of spheres; it has no atom coordinates
