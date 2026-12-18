from __future__ import annotations

from typing import Dict

import numpy as np


def suv_like_curve(concentration_nM: np.ndarray, injected_dose_nmol: float, apparent_vd_L: float) -> np.ndarray:
    denom = injected_dose_nmol / max(apparent_vd_L, 1e-9)
    return np.clip(concentration_nM, 0.0, None) / max(denom, 1e-12)


def build_suv_like_outputs(
    concentrations: Dict[str, np.ndarray],
    injected_dose_nmol: float,
    apparent_vd_L: float,
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for organ, curve in concentrations.items():
        out[organ] = curve if organ == "time" else suv_like_curve(curve, injected_dose_nmol, apparent_vd_L)
    return out


def amount_fraction_curve(amount_nmol: np.ndarray, injected_dose_nmol: float) -> np.ndarray:
    return np.clip(amount_nmol, 0.0, None) / max(injected_dose_nmol, 1e-12)
