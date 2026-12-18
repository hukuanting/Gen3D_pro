"""AptaGen-3D research pipelines."""

from pathlib import Path

# Preserve the public scripts.* module namespace across workflow directories.
_root = Path(__file__).resolve().parent
__path__ = [str(_root / name) for name in (
    "02_data_processing", "04_model_training", "07_validation"
)]
