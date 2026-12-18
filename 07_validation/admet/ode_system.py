from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from compartments import PAPER_TISSUES, REPORT_ALIASES, REPORT_ORGAN_ORDER, SIMULATION_TISSUES


@dataclass
class SimulationResult:
    concentrations_nM: Dict[str, np.ndarray]
    amount_states_nmol: Dict[str, np.ndarray]
    metadata: Dict[str, Any]


class TMDDModule:
    def __init__(self, config: Dict[str, Any]) -> None:
        tmdd = config["tmdd"]
        self.enabled = bool(tmdd["enabled"])
        self.kon = float(tmdd["kon_nM_h"])
        self.koff = float(tmdd["koff_h"])
        self.kint = float(tmdd["kint_h"])
        self.R0 = float(tmdd["receptor_conc_nM"])
        self.kdeg_R = self.koff * 0.10
        self.ksyn = self.kdeg_R * self.R0

    def derivatives(self, c_free: float, receptor: float, complexed: float) -> Tuple[float, float, float]:
        if not self.enabled:
            return 0.0, 0.0, 0.0
        binding = self.kon * c_free * receptor
        unbinding = self.koff * complexed
        internalize = self.kint * complexed
        d_r = self.ksyn - self.kdeg_R * receptor - binding + unbinding
        d_rc = binding - unbinding - internalize
        return internalize, d_r, d_rc


class WholeBodyPBPKModel:
    def __init__(self, pk: Any, inferred: Any, config: Dict[str, Any]) -> None:
        self.pk = pk
        self.inferred = inferred
        self.cfg = config
        self.tmdd = TMDDModule(config)
        self.paper_strict_mode = bool(config.get("paper_strict_mode", True))
        self.tissues = list(SIMULATION_TISSUES)
        self.q_hepatic_out = (
            PAPER_TISSUES["liver"].blood_flow_L_h
            + PAPER_TISSUES["spleen"].blood_flow_L_h
            + PAPER_TISSUES["stomach"].blood_flow_L_h
            + PAPER_TISSUES["intestine"].blood_flow_L_h
        )
        self.idx_cv = {organ: 2 + i for i, organ in enumerate(self.tissues)}
        self.idx_ce = {organ: 2 + len(self.tissues) + i for i, organ in enumerate(self.tissues)}
        self.idx_r = 2 + 2 * len(self.tissues)
        self.idx_rc = self.idx_r + 1
        self.idx_bladder = self.idx_r + 2
        self.idx_gb = self.idx_r + 3
        self.idx_depot = self.idx_r + 4

    def simulate(self) -> SimulationResult:
        t_eval = np.linspace(0.0, self.cfg["t_max_h"], self.cfg["n_timepoints"])
        dose_nmol = (self.cfg["dose_mg"] * 1e6) / 10000.0
        route = self.cfg["dose_route"]

        y0 = np.zeros(self.idx_depot + 1, dtype=float)
        if route == "iv":
            y0[0] = dose_nmol / PAPER_TISSUES["aorta"].vascular_volume_L
        else:
            y0[self.idx_depot] = dose_nmol * self.pk.bioavailability_F
        y0[self.idx_r] = self.tmdd.R0

        sol = solve_ivp(
            self._ode,
            (0.0, self.cfg["t_max_h"]),
            y0,
            t_eval=t_eval,
            method="LSODA",
            rtol=1e-6,
            atol=1e-8,
            max_step=0.05,
        )
        if not sol.success:
            raise RuntimeError(sol.message)

        result = {"time": sol.t, "aorta": np.clip(sol.y[0], 0.0, None), "venous": np.clip(sol.y[1], 0.0, None)}
        for organ in self.tissues:
            tissue = PAPER_TISSUES[organ]
            v_v = tissue.vascular_volume_L
            v_ev = tissue.extravascular_volume_L
            v_tot = max(tissue.total_volume_L, 1e-9)
            cv = np.maximum(sol.y[self.idx_cv[organ]], 0.0)
            ce = np.maximum(sol.y[self.idx_ce[organ]], 0.0)
            result[organ] = (cv * v_v + ce * v_ev) / v_tot

        for alias, source in REPORT_ALIASES.items():
            result[alias] = result[source]

        return SimulationResult(
            concentrations_nM=result,
            amount_states_nmol={
                "bladder_nmol": np.clip(sol.y[self.idx_bladder], 0.0, None),
                "gallbladder_nmol": np.clip(sol.y[self.idx_gb], 0.0, None),
            },
            metadata={
                "dose_nmol": dose_nmol,
                "organ_order": list(REPORT_ORGAN_ORDER),
                "provenance": self.inferred.organ_provenance,
            },
        )

    def _ode(self, _t: float, y: np.ndarray) -> np.ndarray:
        dy = np.zeros_like(y)
        c_aorta = max(y[0], 0.0)
        c_venous = max(y[1], 0.0)
        fu = self.inferred.fu
        kdeg = self.pk.k_deg_h

        cv = {organ: max(y[self.idx_cv[organ]], 0.0) for organ in self.tissues}
        ce = {organ: max(y[self.idx_ce[organ]], 0.0) for organ in self.tissues}

        if self.cfg["dose_route"] != "iv":
            depot = max(y[self.idx_depot], 0.0)
            input_rate = self.pk.ka_h * depot / PAPER_TISSUES["venous"].vascular_volume_L
            dy[self.idx_depot] = -self.pk.ka_h * depot
        else:
            input_rate = 0.0

        # Paper core: Eqs. S1-S6. Extension: subtract kdeg * C from each
        # concentration state as a global first-order degradation process.
        systemic_return = (
            PAPER_TISSUES["brain"].blood_flow_L_h * cv["brain"]
            + PAPER_TISSUES["heart"].blood_flow_L_h * cv["heart"]
            + PAPER_TISSUES["kidney"].blood_flow_L_h * cv["kidney"]
            + PAPER_TISSUES["muscle"].blood_flow_L_h * cv["muscle"]
            + PAPER_TISSUES["bone"].blood_flow_L_h * cv["bone"]
            + PAPER_TISSUES["adipose"].blood_flow_L_h * cv["adipose"]
            + PAPER_TISSUES["other"].blood_flow_L_h * cv["other"]
            + self.q_hepatic_out * cv["liver"]
        )
        if not self.paper_strict_mode:
            systemic_return += PAPER_TISSUES["tumor"].blood_flow_L_h * cv["tumor"]

        dy[1] = (systemic_return - PAPER_TISSUES["venous"].blood_flow_L_h * c_venous) / PAPER_TISSUES["venous"].vascular_volume_L
        dy[1] += input_rate
        dy[1] -= kdeg * c_venous

        dy[0] = (
            PAPER_TISSUES["aorta"].blood_flow_L_h * (cv["lung"] - c_aorta)
        ) / PAPER_TISSUES["aorta"].vascular_volume_L - kdeg * c_aorta

        for organ in self.tissues:
            if organ == "tumor":
                ps = self.inferred.tumor_ps_L_h
                pc = self.inferred.tumor_pc
            else:
                ps = self.inferred.organ_ps_L_h[organ]
                pc = self.inferred.organ_pc[organ]

            tissue = PAPER_TISSUES[organ]
            exchange = fu * ps * (cv[organ] - ce[organ] / max(pc, 1e-9))

            if organ == "lung":
                vascular_flux = tissue.blood_flow_L_h * (c_venous - cv[organ]) - exchange
            elif organ == "liver":
                vascular_flux = (
                    PAPER_TISSUES["liver"].blood_flow_L_h * c_aorta
                    + PAPER_TISSUES["spleen"].blood_flow_L_h * cv["spleen"]
                    + PAPER_TISSUES["stomach"].blood_flow_L_h * cv["stomach"]
                    + PAPER_TISSUES["intestine"].blood_flow_L_h * cv["intestine"]
                    - self.q_hepatic_out * cv[organ]
                    - exchange
                )
                if not self.paper_strict_mode:
                    vascular_flux -= self.inferred.cl_biliary_L_h * cv[organ]
            else:
                vascular_flux = tissue.blood_flow_L_h * (c_aorta - cv[organ]) - exchange
                if organ == "kidney":
                    vascular_flux -= self.inferred.cl_renal_L_h * cv[organ]

            dy[self.idx_cv[organ]] = vascular_flux / max(tissue.vascular_volume_L, 1e-9) - kdeg * cv[organ]
            dy[self.idx_ce[organ]] = exchange / max(tissue.extravascular_volume_L, 1e-9) - kdeg * ce[organ]

        if not self.paper_strict_mode:
            internalize, d_r, d_rc = self.tmdd.derivatives(
                ce["tumor"],
                max(y[self.idx_r], 0.0),
                max(y[self.idx_rc], 0.0),
            )
            dy[self.idx_ce["tumor"]] -= internalize
            dy[self.idx_r] = d_r
            dy[self.idx_rc] = d_rc
        else:
            dy[self.idx_r] = 0.0
            dy[self.idx_rc] = 0.0

        kidney_total = self._total_concentration("kidney", cv["kidney"], ce["kidney"])
        dy[self.idx_bladder] = self.inferred.cl_renal_L_h * kidney_total

        if self.paper_strict_mode:
            dy[self.idx_gb] = 0.0
        else:
            liver_total = self._total_concentration("liver", cv["liver"], ce["liver"])
            dy[self.idx_gb] = self.inferred.cl_biliary_L_h * liver_total

        return dy

    def _total_concentration(self, organ: str, cv: float, ce: float) -> float:
        tissue = PAPER_TISSUES[organ]
        return (cv * tissue.vascular_volume_L + ce * tissue.extravascular_volume_L) / max(tissue.total_volume_L, 1e-9)
