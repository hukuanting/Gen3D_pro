# Gradient Attribution Report

This report compares three gradient-based feature attribution methods for the scorer wrapper.

## Methods

- Vanilla saliency: local gradient of compatibility logit with respect to mean `x_lock` site features.
- Integrated gradients: path integral from background mean feature vector to each sample.
- Expected gradients: randomized baseline variant that approximates SHAP-style gradient attribution.

## Biological Interpretation

Agreement across methods strengthens confidence that the scorer repeatedly uses the same protein-site chemistry and geometry features.
Disagreement identifies model regions where attribution is unstable and should be checked with perturbation or occlusion tests.