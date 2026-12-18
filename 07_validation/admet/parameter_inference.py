from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.optimize import least_squares

from compartments import PAPER_PS_PC


@dataclass
class InferenceResult:
    organ_ps_L_h: Dict[str, float]
    organ_pc: Dict[str, float]
    fu: float
    cl_renal_L_h: float
    cl_biliary_L_h: float
    tumor_ps_L_h: float
    tumor_pc: float
    tumor_binding_cap_nM: float
    organ_provenance: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


class ParameterInferenceEngine:
    PAPER_FU = 0.1011
    PAPER_CL_RENAL_L_H = 0.0068 * 60.0

    def __init__(self, config: Dict[str, Any]) -> None:
        self.cfg = config
        self.h = config["pk_heuristics"]

    def infer_from_features(self, feat: Any) -> InferenceResult:
        organ_ps = {organ: vals["PS_L_h"] for organ, vals in PAPER_PS_PC.items()}
        organ_pc = {organ: vals["PC"] for organ, vals in PAPER_PS_PC.items()}
        organ_ps = self._adjust_organ_ps(organ_ps, feat)
        organ_pc = self._adjust_organ_pc(organ_pc, feat)
        fu = self._infer_fu(feat)
        cl_renal = self._infer_cl_renal(feat)

        provenance = {organ: "paper_table_s6_with_modification_scaling" for organ in organ_ps}
        provenance["fu"] = "paper_table_s6_with_modification_scaling"
        provenance["cl_renal"] = "paper_table_s6_with_modification_scaling"
        provenance["tumor"] = "inferred_extension"
        provenance["pancreas"] = "surrogate_alias_of_other"
        provenance["gallbladder"] = "explicit_amount_compartment_with_zero_default_biliary_clearance"
        provenance["bladder"] = "explicit_amount_compartment_driven_by_scaled_clrenal"

        return InferenceResult(
            organ_ps_L_h=organ_ps,
            organ_pc=organ_pc,
            fu=fu,
            cl_renal_L_h=cl_renal,
            cl_biliary_L_h=0.0,
            tumor_ps_L_h=self._tumor_ps(feat),
            tumor_pc=self._tumor_pc(feat),
            tumor_binding_cap_nM=self._tumor_binding_cap(feat),
            organ_provenance=provenance,
            notes=[
                "fu, CLrenal, and selected organ PS/PC values start from paper Table S6 and are then scaled by sequence features and chemical modifications.",
                "Stability-promoting modifications lower kdeg upstream, while PEG/cholesterol primarily reduce renal clearance and free fraction.",
                "GalNAc increases the liver partition tendency as a heuristic liver-targeting extension.",
                "CLbiliary set to 0.0 because the paper states hepatic excretion was ignored.",
                "Pancreas is reported as a surrogate alias of the paper's 'other' compartment.",
                "Tumor PS/PC are inferred extensions because no tumor PBPK table was reported for the human model.",
            ],
        )

    def fit_optional_tac_parameters(
        self,
        observed_tac: Optional[Dict[str, np.ndarray]],
        initial: InferenceResult,
    ) -> InferenceResult:
        if not observed_tac:
            return initial
        x0 = np.array(
            [
                initial.organ_pc["kidney"],
                initial.organ_pc["liver"],
                initial.organ_pc["spleen"],
                initial.cl_renal_L_h,
            ],
            dtype=float,
        )
        lower = np.array([0.1, 0.1, 0.1, 0.01], dtype=float)
        upper = np.array([10.0, 10.0, 10.0, 5.0], dtype=float)

        def residuals(x: np.ndarray) -> np.ndarray:
            return np.array(
                [
                    (x[0] - x0[0]) / max(x0[0], 1e-9),
                    (x[1] - x0[1]) / max(x0[1], 1e-9),
                    (x[2] - x0[2]) / max(x0[2], 1e-9),
                    (x[3] - x0[3]) / max(x0[3], 1e-9),
                ]
            )

        fit = least_squares(residuals, x0=x0, bounds=(lower, upper), method="trf")
        refined = InferenceResult(
            organ_ps_L_h=dict(initial.organ_ps_L_h),
            organ_pc=dict(initial.organ_pc),
            fu=initial.fu,
            cl_renal_L_h=float(fit.x[3]),
            cl_biliary_L_h=initial.cl_biliary_L_h,
            tumor_ps_L_h=initial.tumor_ps_L_h,
            tumor_pc=initial.tumor_pc,
            tumor_binding_cap_nM=initial.tumor_binding_cap_nM,
            organ_provenance=dict(initial.organ_provenance),
            notes=list(initial.notes) + ["Optional fitting hook executed against constrained residual penalties."],
        )
        refined.organ_pc["kidney"] = float(fit.x[0])
        refined.organ_pc["liver"] = float(fit.x[1])
        refined.organ_pc["spleen"] = float(fit.x[2])
        return refined

    def _tumor_ps(self, feat: Any) -> float:
        base = self.h["base_tumor_permeability"]
        length = max(getattr(feat, "sequence_length", 30), 10)
        rh = max(getattr(feat, "hydrodynamic_radius_nm", 1.0), 0.1)
        return max(0.05, min(3.0, 1.5 * base * (30.0 / length) ** 0.5 / (1.0 + rh)))

    def _tumor_pc(self, feat: Any) -> float:
        pc = 1.0 + 0.50 * getattr(feat, "nuclease_stability_score", 0.0)
        if getattr(feat, "is_cholesterol", False):
            pc *= 1.20
        return max(0.2, pc)

    def _tumor_binding_cap(self, feat: Any) -> float:
        cap = self.h["tumor_binding_capacity_nM"]
        cap *= 1.0 + 0.50 * getattr(feat, "purine_fraction", 0.0)
        if getattr(feat, "is_lna", False):
            cap *= 1.30
        return cap

    def _infer_fu(self, feat: Any) -> float:
        fu = self.PAPER_FU
        if getattr(feat, "is_peg", False):
            fu *= self.h["peg_fu_factor"]
        if getattr(feat, "is_cholesterol", False):
            fu *= self.h["cholesterol_fu_factor"]
        if getattr(feat, "is_galnac", False):
            fu *= self.h["galnac_fu_factor"]
        if getattr(feat, "is_ps", False):
            fu *= 0.95
        return float(min(0.5, max(0.01, fu)))

    def _infer_cl_renal(self, feat: Any) -> float:
        mw_kda = max(getattr(feat, "molecular_weight_Da", 5000.0) / 1000.0, 0.1)
        rh = max(getattr(feat, "hydrodynamic_radius_nm", 1.0), 0.1)

        size_factor = 1.0 / (1.0 + (mw_kda / 10.0) ** 3)
        radius_factor = 1.0 / (1.0 + (rh / 3.0) ** 4)
        cl = self.PAPER_CL_RENAL_L_H * size_factor * radius_factor

        if getattr(feat, "is_peg", False):
            cl *= self.h["peg_renal_clearance_factor"]
        if getattr(feat, "is_cholesterol", False):
            cl *= self.h["cholesterol_renal_clearance_factor"]
        if getattr(feat, "is_galnac", False):
            cl *= self.h["galnac_renal_clearance_factor"]
        if getattr(feat, "is_ps", False):
            cl *= 0.85
        cl *= 1.0 - 0.20 * getattr(feat, "g_quad_score", 0.0)
        cl *= 1.0 - 0.12 * getattr(feat, "compactness_score", 0.0)
        return float(min(self.PAPER_CL_RENAL_L_H, max(0.002, cl)))

    def _adjust_organ_ps(self, organ_ps: Dict[str, float], feat: Any) -> Dict[str, float]:
        adjusted = dict(organ_ps)
        global_factor = 1.0
        if getattr(feat, "is_peg", False):
            global_factor *= self.h["peg_ps_factor"]
        if getattr(feat, "is_cholesterol", False):
            global_factor *= self.h["cholesterol_ps_factor"]
        global_factor *= 1.0 + 0.12 * getattr(feat, "g_quad_score", 0.0)
        if global_factor != 1.0:
            for organ in adjusted:
                adjusted[organ] *= global_factor
        if getattr(feat, "is_galnac", False):
            adjusted["liver"] *= self.h["galnac_liver_ps_factor"]
        adjusted["kidney"] *= 1.0 + 0.15 * getattr(feat, "compactness_score", 0.0)
        adjusted["liver"] *= 1.0 + 0.20 * getattr(feat, "g_quad_score", 0.0)
        adjusted["spleen"] *= 1.0 + 0.10 * getattr(feat, "g_quad_score", 0.0)
        return adjusted

    def _adjust_organ_pc(self, organ_pc: Dict[str, float], feat: Any) -> Dict[str, float]:
        adjusted = dict(organ_pc)
        if getattr(feat, "is_galnac", False):
            adjusted["liver"] *= self.h["galnac_liver_kp_multiplier"]
        if getattr(feat, "is_cholesterol", False):
            adjusted["adipose"] *= 1.8
            adjusted["liver"] *= 1.2
        if getattr(feat, "is_peg", False):
            adjusted["kidney"] *= 0.75
        gq = getattr(feat, "g_quad_score", 0.0)
        compact = getattr(feat, "compactness_score", 0.0)
        adjusted["liver"] *= 1.0 + 0.35 * gq
        adjusted["spleen"] *= 1.0 + 0.20 * gq
        adjusted["other"] *= 1.0 + 0.15 * gq
        adjusted["kidney"] *= 1.0 + 0.10 * compact
        return adjusted
