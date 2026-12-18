# Generator Attention Task Report

## Current Status
This task has usable first-pass cross-attention results. Raw heatmaps, residue labels, generated sequences, and three figures were copied from `explainable/xai/generator/` into this task folder.

## Biological Interpretation
The conditional generator uses protein-site context while producing DNA bases. The cross-attention maps show which protein residues are most attended to at each generated DNA position. This is a useful model-behavior visualization: it tests whether sequence generation is conditioned on a localized protein site rather than behaving like an unconditional DNA language model.

## Artifact Summary
- Generated sequences: 5
- Sequence lengths: 33, 30, 28, 30, 29
- Protein residue labels: 19
- Heatmap shapes:
  - `[33, 19]`
  - `[30, 19]`
  - `[28, 19]`
  - `[30, 19]`
  - `[29, 19]`
- Main figures:
  - `cross_attn_seq1.png`
  - `cross_attn_mean.png`
  - `cross_attn_residue_importance.png`

## Top Attended Residues
| Rank | Residue | Mean attention |
|---:|---|---:|
| 1 | R12 | 0.0673 |
| 2 | R11 | 0.0634 |
| 3 | R19 | 0.0607 |
| 4 | R4 | 0.0605 |
| 5 | R5 | 0.0596 |
| 6 | R9 | 0.0541 |
| 7 | R1 | 0.0531 |
| 8 | R3 | 0.0530 |
| 9 | R13 | 0.0527 |
| 10 | R16 | 0.0526 |

## What This Supports
- The generator has a traceable protein-to-DNA conditioning signal.
- Attention is distributed across a compact residue set, which is expected for a local binding patch.
- The residue importance bar chart is the clearest figure for presentation; the heatmaps are better as supplemental detail.

## Limitations
- Attention is not a causal explanation. It should be paired with residue masking or perturbation tests before claiming causal residue importance.
- Current residue labels are generic (`R1`, `R2`, ...). A stronger report should map these to chain/residue identifiers from the original site graph.
- Sequence quality still requires scorer, structure, and biochemical filtering.

## Review Checklist
- Verify every heatmap column has a residue label.
- Verify row-normalized attention is used for all heatmaps.
- Use `cross_attn_residue_importance.png` in the main panel and `cross_attn_mean.png` as supplemental evidence.

## Contact-Aware Follow-Up
A contact-aware teacher-forced attention analysis was added for the provided HD22/thrombin sample:

- `contact_aware/contact_aware_cross_attention_bar.png`
- `contact_aware/contact_aware_cross_attention_heatmap.png`
- `contact_aware/Contact_Aware_Attention_Report.md`

The analysis was corrected to include both HD22 sites because `model_S2_1.cif` is a full-HD22 design rather than an S2-only design. Contact residues were not enriched in either site:

- `D_S1`: contact mean 0.0109, non-contact mean 0.0122, enrichment 0.90x, permutation p-value 0.8663.
- `D_S2`: contact mean 0.0745, non-contact mean 0.0774, enrichment 0.96x, permutation p-value 0.5950.

This does not invalidate the model, but it means this sample's cross-attention should be described as broad protein-site conditioning rather than direct contact-residue importance.
