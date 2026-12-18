# Contact-Aware Generator Attention Report

## Corrected Scope
`model_S2_1.cif` is a design for the full HD22 binding context, not only for site S2. The analysis was therefore corrected to run both HD22 sites detected from `hd22_ans.cif`:

- `D_S1`
- `D_S2`

The previous S2-only interpretation should be considered superseded by this all-site report.

## Question
Can generator cross-attention become more biologically interpretable if known protein-DNA contact residues are marked on the residue-importance plot?

Yes. This is a scientifically reasonable test. If contact residues receive higher cross-attention, then the generator's conditioning signal is spatially aligned with the binding interface. If they do not, that is also informative because it limits how strongly we can interpret attention as contact importance.

## Sample
- Binding-site complex source: `explainable/hd22_ans.cif`
- Pure protein source: `explainable/thrombin.cif`
- AF complex reference: `explainable/model_S2_1.cif`
- Predicted aptamer sequence: `TGGGGGCGTAGTGGGTGGGTAGGTGGTGGGGA`
- Sequence length: 35 nt
- Sites analyzed: `D_S1`, `D_S2`

## Outputs
- `all_sites_contact_attention_summary.png`
- `all_sites_contact_attention_summary.csv`
- `all_sites_contact_attention_metrics.json`
- `D_S1/contact_aware_cross_attention_bar.png`
- `D_S1/contact_aware_cross_attention_heatmap.png`
- `D_S2/contact_aware_cross_attention_bar.png`
- `D_S2/contact_aware_cross_attention_heatmap.png`

## All-Site Result
| Site | Site nodes | Contact nodes | Contact mean | Non-contact mean | Enrichment | Permutation p-value |
|---|---:|---:|---:|---:|---:|---:|
| D_S1 | 85 | 28 | 0.0109 | 0.0122 | 0.90x | 0.8663 |
| D_S2 | 13 | 2 | 0.0745 | 0.0774 | 0.96x | 0.5950 |

## Interpretation
The contact-marking idea is biologically sound, but this full-HD22 analysis does not show contact-residue attention enrichment in either site. In both `D_S1` and `D_S2`, the average attention on contact nodes is slightly lower than the average attention on non-contact nodes.

This should not be overinterpreted as "the generator is wrong." It means that, for this sample and this attention extraction method, cross-attention is not aligned strongly enough with direct contact residues to claim contact-residue explanation.

## What We Can Say
We can say:

> We tested whether generator cross-attention is enriched on known HD22-thrombin contact residues across both detected binding sites. In this sample, contact nodes were not enriched, indicating that attention should be interpreted as a broad conditioning signal rather than direct contact-residue importance.

We should not say:

> The generator has proven that contact residues drive aptamer generation.

## Scientific Meaning
The result suggests one or more of the following:

1. The generator may attend to broader site-context residues, not only direct contact residues.
2. Contact labels from `hd22_ans.cif` may not perfectly match the AF-predicted `model_S2_1.cif` design pose.
3. Cross-attention may encode global conditioning rather than local physical contact.
4. The model may need residue-level perturbation or masking analysis before contact importance can be claimed.

## Recommended Next Step
Compute contacts directly from `model_S2_1.cif`, compare those contacts against the `hd22_ans.cif` contact masks, and then repeat the enrichment test. The strongest evidence would be:

1. Contact enrichment across both known-complex contacts and AF-predicted contacts.
2. Higher attention on contacts across multiple generated sequences, not only one sample.
3. Score or generation degradation after masking high-attention contact residues.

