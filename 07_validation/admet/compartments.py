from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class TissueCompartment:
    name: str
    total_volume_L: float
    vascular_volume_L: float
    extravascular_volume_L: float
    blood_flow_L_h: float


CARDIAC_OUTPUT_L_H = 5.66 * 60.0


PAPER_TISSUES: Dict[str, TissueCompartment] = {
    "aorta": TissueCompartment("aorta", 0.35, 0.35, 0.0, CARDIAC_OUTPUT_L_H),
    "venous": TissueCompartment("venous", 0.79, 0.79, 0.0, CARDIAC_OUTPUT_L_H),
    "lung": TissueCompartment("lung", 0.80, 0.4640, 0.3360, CARDIAC_OUTPUT_L_H),
    "brain": TissueCompartment("brain", 1.54, 0.0616, 1.4784, 0.71 * 60.0),
    "heart": TissueCompartment("heart", 0.41, 0.0574, 0.3526, 0.23 * 60.0),
    "liver": TissueCompartment("liver", 2.09, 0.3553, 1.7347, 0.37 * 60.0),
    "spleen": TissueCompartment("spleen", 0.15, 0.0495, 0.1005, 0.15 * 60.0),
    "stomach": TissueCompartment("stomach", 0.15, 0.0045, 0.1455, 0.06 * 60.0),
    "intestine": TissueCompartment("intestine", 1.01, 0.0202, 0.9898, 0.80 * 60.0),
    "kidney": TissueCompartment("kidney", 0.41, 0.0943, 0.3157, 1.16 * 60.0),
    "muscle": TissueCompartment("muscle", 27.52, 0.8256, 26.6944, 0.95 * 60.0),
    "bone": TissueCompartment("bone", 8.42, 0.2526, 8.1674, 0.27 * 60.0),
    "adipose": TissueCompartment("adipose", 23.23, 0.4646, 22.7654, 0.06 * 60.0),
    "other": TissueCompartment("other", 4.13, 1.0369, 3.0931, 0.36 * 60.0),
    "tumor": TissueCompartment("tumor", 0.05, 0.005, 0.045, 1.5),
}


PAPER_PS_PC = {
    "lung": {"PS_L_h": 0.0106 * 60.0, "PC": 0.4083},
    "brain": {"PS_L_h": 0.0035 * 60.0, "PC": 0.0152},
    "heart": {"PS_L_h": 0.0286 * 60.0, "PC": 0.1941},
    "liver": {"PS_L_h": 0.0275 * 60.0, "PC": 1.0681},
    "spleen": {"PS_L_h": 0.0010 * 60.0, "PC": 0.7579},
    "stomach": {"PS_L_h": 0.0057 * 60.0, "PC": 0.2323},
    "intestine": {"PS_L_h": 0.0217 * 60.0, "PC": 0.3037},
    "kidney": {"PS_L_h": 0.0144 * 60.0, "PC": 2.2492},
    "muscle": {"PS_L_h": 0.0807 * 60.0, "PC": 0.0486},
    "bone": {"PS_L_h": 0.0157 * 60.0, "PC": 0.0787},
    "adipose": {"PS_L_h": 0.0129 * 60.0, "PC": 0.0405},
    "other": {"PS_L_h": 0.0213 * 60.0, "PC": 1.7794},
}


SIMULATION_TISSUES: List[str] = [
    "lung",
    "brain",
    "heart",
    "liver",
    "spleen",
    "stomach",
    "intestine",
    "kidney",
    "muscle",
    "bone",
    "adipose",
    "other",
    "tumor",
]


REPORT_ORGAN_ORDER: List[str] = [
    "aorta",
    "venous",
    "heart",
    "lung",
    "liver",
    "kidney",
    "spleen",
    "stomach",
    "pancreas",
    "gallbladder",
    "bone",
    "muscle",
    "bladder",
    "tumor",
]


REPORT_ALIASES = {"pancreas": "other"}


PAPER_SUPPORTED_ORGANS: List[str] = [
    "aorta",
    "venous",
    "lung",
    "brain",
    "heart",
    "liver",
    "spleen",
    "stomach",
    "intestine",
    "kidney",
    "muscle",
    "bone",
    "adipose",
    "other",
]


PAPER_FIT_ORGANS: List[str] = ["aorta", "kidney", "liver", "spleen"]


EXTENSION_ORGANS: List[str] = ["pancreas", "gallbladder", "bladder", "tumor"]


CONFUSION_MATRIX_ORGANS: List[str] = [
    "aorta",
    "venous",
    "heart",
    "lung",
    "liver",
    "kidney",
    "spleen",
    "stomach",
    "pancreas",
    "bone",
    "muscle",
    "tumor",
]


VALID_TARGET_ORGANS = [
    "heart",
    "lung",
    "liver",
    "kidney",
    "spleen",
    "stomach",
    "pancreas",
    "bone",
    "muscle",
    "tumor",
]
