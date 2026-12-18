"""
04_model_training/modeling
================
Dual-tower protein-site ↔ aptamer matching system.

Stage A: Site–Aptamer Matching (production backbone)
Stage B: Site-Conditioned Generator (future, interfaces prepared)

Inference contract:
    Input  → pure protein site graph + aptamer sequence
    Output → compatibility score
    dna_* tensors are supervision targets only, never inference inputs.
"""
__version__ = "0.1.0"

from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[2] / "06_inference"))
