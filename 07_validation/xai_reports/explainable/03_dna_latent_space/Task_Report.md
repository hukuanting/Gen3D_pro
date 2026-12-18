# DNA Latent Space Task Report

## Current Status
This task has usable first-pass latent-space figures and embedding tables. Existing outputs from `explainable/DNA_latent/` were copied into this task folder.

## Biological Interpretation
The DNA encoder should organize aptamer sequences in a way that reflects learned sequence features. The t-SNE projection is not a formal proof of clustering, but it is useful for auditing whether thrombin aptamers, high/low KD examples, and other targets collapse into random-looking noise or show structured representation.

## Artifact Summary
- Total DNA samples: 958
- Thrombin samples: 83
- Other-target samples: 875
- Samples with KD: 717
- Thrombin samples with KD: 30
- Embedding dimension: 80
- t-SNE perplexity: 30
- Main figures:
  - `dna_tsne3d_main.png`
  - `dna_tsne3d_multiview.png`
  - `dna_tsne3d_kd.png`

## Figure Interpretation
- `dna_tsne3d_main.png`: overview of DNA encoder latent organization.
- `dna_tsne3d_multiview.png`: robustness check against a single 3D camera angle.
- `dna_tsne3d_kd.png`: thrombin-focused KD view; thrombin points are stars, other targets are grey dots, and only thrombin stars receive KD color coding.

## What This Supports
- The encoder produces a stable, inspectable 80-dimensional DNA representation.
- Thrombin-specific points can be audited against the broader aptamer population.
- KD coloring makes the figure suitable for explaining affinity heterogeneity inside the thrombin subset.

## Limitations
- t-SNE distances are not globally metric; the figure should not be used as quantitative proof of target separability.
- Only 30 thrombin points have KD labels, so KD-gradient interpretation should stay conservative.
- String matching for thrombin labels should be audited before final publication.

## Review Checklist
- Use `dna_tsne3d_kd.png` for the thrombin-KD narrative.
- Use `dna_tsne3d_multiview.png` when defending that the 3D view is not cherry-picked.
- Any quantitative claim should use the embedding table, not visual inspection alone.

