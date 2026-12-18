#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
 AptamerPK v2 — Research-grade Aptamer Pharmacokinetic & PBPK Screening
 Optimized for organ-targeted drug discovery (liver, kidney, tumor, brain…)

 Key improvements over v1:
   • --target_organ flag: ranking adapts to any target organ (liver, tumor, …)
   • New modifications: GalNAc (ASGPR liver targeting), PS backbone,
     2'-OMe, Cholesterol — all with mechanistic PK effects
   • Permeability-limited PBPK (more accurate for modified aptamers)
   • Target-organ selectivity ratio as primary ranking criterion
   • Liver-AUC / off-target-AUC selectivity in metrics
   • Expanded visualization: target organ focus panel, modification radar chart
   • CSV header auto-detects new modification columns
   • Full backward-compatibility with v1 input files

 Pipeline:
   Sequence → Feature Extraction → PK Prediction → PBPK Simulation
           → Exposure Metrics → Candidate Ranking → Visualizations

 Usage:
   python aptamerpk.py                                          # demo, tumor target
   python aptamerpk.py --target_organ liver                     # liver drug mode
   python aptamerpk.py --input aptamers.fasta --target_organ liver
   python aptamerpk.py --input aptamers.csv --target_organ liver --route iv --dose 5
   python aptamerpk.py --input seq.fasta --target_organ kidney --ec50 30 --t_max 96

 CSV modification column examples (case-insensitive, comma-separated):
   modifications
   peg,2f
   galnac,ps
   lna,ome
   cholesterol,2f,ps
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import multiprocessing
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════
#  VALID TARGET ORGANS
# ══════════════════════════════════════════════════════════

VALID_TARGET_ORGANS = ["liver", "kidney", "tumor", "muscle", "brain", "spleen"]

# ══════════════════════════════════════════════════════════
#  LOGGING
# ══════════════════════════════════════════════════════════

def _setup_logger(level: str = "INFO") -> logging.Logger:
    log = logging.getLogger("AptamerPK")
    log.setLevel(getattr(logging, level, logging.INFO))
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)-8s │ %(message)s",
            datefmt="%H:%M:%S",
        ))
        log.addHandler(h)
    return log

logger = _setup_logger()


# ══════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════

DEFAULT_CONFIG: Dict[str, Any] = {
    # ── Simulation ─────────────────────────────────────────
    "t_max_h":          72.0,
    "n_timepoints":     500,
    "dose_mg":          10.0,
    "dose_route":       "iv",
    "ec50_nM":          50.0,
    "random_seed":      42,
    "target_organ":     "liver",   # NEW: ranking target organ

    # ── Human physiology ───────────────────────────────────
    "body_weight_kg":   70.0,
    "plasma_volume_L":  3.0,

    # ── Organ compartments ─────────────────────────────────
    # volume_L  blood_flow_L_h  Kp (base partition coeff)  CL_organ_L_h
    "organs": {
        "plasma": {"volume_L": 3.0,  "blood_flow_L_h": 300.0, "Kp": 1.0,  "CL_organ_L_h": 0.0},
        "liver":  {"volume_L": 1.5,  "blood_flow_L_h": 90.0,  "Kp": 4.0,  "CL_organ_L_h": 0.5},
        "kidney": {"volume_L": 0.3,  "blood_flow_L_h": 72.0,  "Kp": 5.0,  "CL_organ_L_h": 2.0},
        "tumor":  {"volume_L": 0.05, "blood_flow_L_h": 1.5,   "Kp": 6.0,  "CL_organ_L_h": 0.01},
        "muscle": {"volume_L": 35.0, "blood_flow_L_h": 75.0,  "Kp": 0.5,  "CL_organ_L_h": 0.0},
        "brain":  {"volume_L": 1.4,  "blood_flow_L_h": 42.0,  "Kp": 0.05, "CL_organ_L_h": 0.0},
        "spleen": {"volume_L": 0.15, "blood_flow_L_h": 12.0,  "Kp": 3.0,  "CL_organ_L_h": 0.1},
    },

    # ── PK heuristic constants ─────────────────────────────
    "pk_heuristics": {
        "base_renal_CL_L_h":          7.2,
        "gc_renal_factor":             0.8,
        "length_vd_slope":             0.015,
        "base_vd_L_kg":                0.3,
        "base_kdeg_h":                 0.05,
        "stability_kdeg_factor":       0.5,

        # v1 modifications
        "peg_cl_reduction":            0.50,
        "peg_vd_increase":             2.00,
        "fluoro_stability_bonus":      0.30,
        "lna_stability_bonus":         0.40,

        # NEW: additional modifications
        "ps_cl_reduction":             0.30,   # PS backbone: plasma protein binding → slower renal CL
        "ps_stability_bonus":          0.25,   # PS backbone: nuclease resistance
        "ps_vd_increase":              1.40,   # PS backbone: protein binding → ↑Vd
        "ome_stability_bonus":         0.20,   # 2'-OMe: moderate RNase resistance
        "ome_cl_reduction":            0.10,   # 2'-OMe: mild CL reduction
        "galnac_liver_kp_multiplier":  6.00,   # GalNAc: ASGPR-mediated hepatic uptake (key!)
        "galnac_cl_reduction":         0.20,   # GalNAc: receptor-mediated clearance (slower renal)
        "galnac_stability_bonus":      0.10,   # GalNAc: minor stability effect
        "cholesterol_vd_increase":     1.80,   # Cholesterol: lipophilic → ↑Vd
        "cholesterol_cl_reduction":    0.35,   # Cholesterol: protein binding → ↓CL
        "cholesterol_stability_bonus": 0.15,

        "mw_renal_threshold_Da":       30_000,
        "mw_renal_penalty":            0.30,
        "base_tumor_permeability":     0.02,
        "tumor_binding_capacity_nM":   1000.0,
    },

    # ── TMDD (Target-Mediated Drug Disposition) ─────────────
    "tmdd": {
        "enabled":          True,
        "kon_nM_h":         0.001,
        "koff_h":           0.10,
        "kint_h":           0.05,
        "receptor_conc_nM": 100.0,
    },

    # ── Ranking weights ─────────────────────────────────────
    "ranking": {
        "target_auc_weight":     1.0,   # ↑ exposure at target organ
        "selectivity_weight":    0.8,   # ↑ target/off-target AUC ratio
        "renal_cl_penalty":      0.6,   # ↓ renal clearance (safety)
        "exposure_time_weight":  0.4,   # ↑ T > EC50
    },

    # ── Nucleotide molecular weights (Da) ───────────────────
    "nucleotide_mw": {
        "A": 313.2, "T": 304.2, "G": 329.2,
        "C": 289.2, "U": 306.2,
    },
    "phosphate_mw": 79.0,

    # ── Output ──────────────────────────────────────────────
    "output_dir":        "aptamerpk_output",
    "plot_dpi":          150,
    "max_plot_aptamers": 12,
}


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    cfg = _deep_copy(DEFAULT_CONFIG)
    if path and Path(path).exists():
        try:
            import yaml
            with open(path) as f:
                user = yaml.safe_load(f)
            _deep_update(cfg, user)
            logger.info(f"Loaded config: {path}")
        except ImportError:
            logger.warning("PyYAML not installed — using built-in defaults.")
    return cfg


def _deep_copy(d: dict) -> dict:
    import copy
    return copy.deepcopy(d)


def _deep_update(base: dict, update: dict) -> None:
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v


# ══════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ══════════════════════════════════════════════════════════

# All supported modifications and their internal keys
ALL_MODS = ["peg", "fluoro_2", "lna", "ps", "ome", "galnac", "cholesterol"]

def _default_mods() -> Dict[str, bool]:
    return {m: False for m in ALL_MODS}


@dataclass
class AptamerRecord:
    """Raw aptamer sequence and modification flags."""
    seq_id: str
    sequence: str
    modifications: Dict[str, bool] = field(default_factory=_default_mods)

    def __post_init__(self) -> None:
        self.sequence = self.sequence.upper().strip()
        # ensure all mod keys exist (backward compat with v1)
        for m in ALL_MODS:
            self.modifications.setdefault(m, False)

    @property
    def mod_summary(self) -> str:
        active = [k for k, v in self.modifications.items() if v]
        return ",".join(active) if active else "unmodified"


@dataclass
class BiophysicalFeatures:
    """
    Sequence-derived biophysical descriptors.

    Descriptor → mechanistic PK parameter mapping:
      sequence_length / MW         → renal filtration rate (GFR cutoff ~30 kDa)
      gc_content / delta_G         → nuclease stability, secondary structure
      net_charge                   → plasma protein binding, tissue partitioning
      hydrodynamic_radius_nm       → GFR-based filtration, EPR effect
      nuclease_stability_score     → k_deg, bioavailability
      is_peg                       → ↓CL, ↑Vd
      is_fluoro_2                  → ↑stability (RNase A resistance)
      is_lna                       → ↑binding affinity, ↑stability
      is_ps                        → ↑plasma protein binding, ↑Vd, ↓renal CL [NEW]
      is_ome                       → ↑stability (2'-OMe, mild) [NEW]
      is_galnac                    → ASGPR-mediated hepatic targeting [NEW]
      is_cholesterol               → lipophilic anchoring, ↑Vd [NEW]
    """
    seq_id:                   str
    sequence_length:          int
    molecular_weight_Da:      float
    gc_content:               float
    net_charge_pH74:          float
    delta_G_kcal_mol:         float
    hydrodynamic_radius_nm:   float
    nuclease_stability_score: float
    is_peg:                   bool
    is_fluoro_2:              bool
    is_lna:                   bool
    is_ps:                    bool
    is_ome:                   bool
    is_galnac:                bool
    is_cholesterol:           bool
    purine_fraction:          float
    pyrimidine_fraction:      float
    au_content:               float


@dataclass
class PKParameters:
    """Mechanistic pharmacokinetic parameters for one aptamer (per-hour)."""
    seq_id:               str
    CL_renal_L_h:         float
    CL_total_L_h:         float
    Vd_L:                 float
    k_deg_h:              float
    t_half_h:             float
    tissue_permeability:  float
    tumor_binding_cap_nM: float
    bioavailability_F:    float
    ka_h:                 float
    organ_Kp:             Dict[str, float] = field(default_factory=dict)


@dataclass
class PKMetrics:
    """Exposure and selectivity metrics from PBPK simulation."""
    seq_id:                  str
    plasma_auc_nM_h:         float
    liver_auc_nM_h:          float
    kidney_auc_nM_h:         float
    tumor_auc_nM_h:          float
    spleen_auc_nM_h:         float
    muscle_auc_nM_h:         float
    brain_auc_nM_h:          float
    target_auc_nM_h:         float   # AUC at user-specified target organ
    plasma_cmax_nM:          float
    target_cmax_nM:          float
    plasma_tmax_h:           float
    time_above_ec50_h:       float
    target_selectivity:      float   # target_AUC / mean(off-target_AUC)
    plasma_t_half_obs_h:     float
    residence_time_h:        float


# ══════════════════════════════════════════════════════════
#  SECONDARY STRUCTURE (ViennaRNA or fallback)
# ══════════════════════════════════════════════════════════

class ViennaRNAInterface:
    """
    ViennaRNA wrapper for ΔG prediction.
    Falls back to nearest-neighbor thermodynamic approximation
    (SantaLucia 1998) when ViennaRNA is not installed.
    """

    def __init__(self) -> None:
        self._available = False
        try:
            import RNA  # type: ignore
            self._rna = RNA
            self._available = True
            logger.info("ViennaRNA found — using real MFE folding.")
        except ImportError:
            logger.info("ViennaRNA not available — using analytical ΔG approximation.")

    def fold(self, sequence: str) -> Tuple[str, float]:
        if self._available:
            md = self._rna.md()
            fc = self._rna.fold_compound(sequence, md)
            structure, mfe = fc.mfe()
            return structure, float(mfe)
        return self._approx_fold(sequence)

    def _approx_fold(self, sequence: str) -> Tuple[str, float]:
        """
        Physics-based approximation:
          ΔG ≈ ΔG_stack(GC) + ΔG_stack(AU) + ΔG_loop_penalty + ΔG_initiation
          GC stacking: −3.0 kcal/mol (SantaLucia 1998)
          AU stacking: −2.0 kcal/mol
          Hairpin loop: +4.0 kcal/mol per loop
          Initiation:   +3.4 kcal/mol
        """
        n = len(sequence)
        gc_count = sum(1 for c in sequence if c in "GC")
        stem_frac = 0.45 + 0.10 * (gc_count / max(n, 1))
        n_pairs   = int(n * stem_frac / 2)
        gc_pairs  = int(n_pairs * gc_count / max(n, 1))
        au_pairs  = n_pairs - gc_pairs
        n_loops   = max(1, n // 15)
        dG = -3.0 * gc_pairs - 2.0 * au_pairs + 4.0 * n_loops + 3.4
        return "." * n, round(dG, 2)


# ══════════════════════════════════════════════════════════
#  FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════

class AptamerFeatureExtractor:
    """
    Converts raw AptamerRecord → BiophysicalFeatures.

    New in v2:
      - GalNAc: +600 Da (triantennary, ~3×200 Da GalNAc units)
      - PS backbone: +16 Da/nt (O→S substitution in phosphodiester)
      - 2'-OMe: +14 Da/nt (methyl group replaces H on 2'-OH)
      - Cholesterol: +386 Da (cholesterol MW)
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config  = config
        self.nuc_mw  = config["nucleotide_mw"]
        self.phos_mw = config["phosphate_mw"]
        self.folder  = ViennaRNAInterface()

    def extract(self, apt: AptamerRecord) -> BiophysicalFeatures:
        seq  = apt.sequence
        n    = len(seq)
        mods = apt.modifications

        mw    = self._molecular_weight(seq, mods)
        gc    = self._gc_content(seq)
        charge = self._net_charge(seq, mods)
        _, dG = self.folder.fold(seq)
        rh    = self._hydrodynamic_radius(mw)
        stab  = self._nuclease_stability(seq, mods, gc)
        pur_fr = sum(1 for c in seq if c in "AG") / max(n, 1)
        au_fr  = sum(1 for c in seq if c in "ATU") / max(n, 1)

        return BiophysicalFeatures(
            seq_id                   = apt.seq_id,
            sequence_length          = n,
            molecular_weight_Da      = mw,
            gc_content               = gc,
            net_charge_pH74          = charge,
            delta_G_kcal_mol         = dG,
            hydrodynamic_radius_nm   = rh,
            nuclease_stability_score = stab,
            is_peg                   = mods.get("peg", False),
            is_fluoro_2              = mods.get("fluoro_2", False),
            is_lna                   = mods.get("lna", False),
            is_ps                    = mods.get("ps", False),
            is_ome                   = mods.get("ome", False),
            is_galnac                = mods.get("galnac", False),
            is_cholesterol           = mods.get("cholesterol", False),
            purine_fraction          = round(pur_fr, 4),
            pyrimidine_fraction      = round(1.0 - pur_fr, 4),
            au_content               = round(au_fr, 4),
        )

    # ── private helpers ────────────────────────────────────

    def _molecular_weight(self, seq: str, mods: Dict) -> float:
        """
        MW = Σ nucleotide_mw + (n-1)×(phosphate_mw − 18) [condensation]
        Modification additions:
          PEG         +20,000 Da (typical 20 kDa PEG chain)
          2'-F        +2 Da/nt  (F replaces OH, ΔMW ≈ +2)
          PS backbone +16 Da/nt (O→S substitution)
          2'-OMe      +14 Da/nt (methyl on 2'-OH)
          GalNAc      +600 Da   (triantennary GalNAc conjugate)
          Cholesterol +386 Da
        """
        mw    = sum(self.nuc_mw.get(c, 313.2) for c in seq)
        bonds = max(len(seq) - 1, 0)
        mw   += bonds * (self.phos_mw - 18.0)
        if mods.get("peg"):        mw += 20_000.0
        if mods.get("fluoro_2"):   mw += 2.0  * len(seq)
        if mods.get("ps"):         mw += 16.0 * len(seq)
        if mods.get("ome"):        mw += 14.0 * len(seq)
        if mods.get("galnac"):     mw += 600.0
        if mods.get("cholesterol"):mw += 386.0
        return round(mw, 1)

    def _gc_content(self, seq: str) -> float:
        if not seq:
            return 0.0
        return round(sum(1 for c in seq if c in "GC") / len(seq), 4)

    def _net_charge(self, seq: str, mods: Dict) -> float:
        """
        pH 7.4: each backbone phosphate = −1 charge.
        PS backbone: partial negative retention (sulfur replaces O, pKa ~1).
        G4 aptamers: partial positive correction from K⁺/Na⁺ coordination.
        """
        n      = len(seq)
        charge = -(n - 1)
        g_frac = sum(1 for c in seq if c == "G") / max(n, 1)
        if g_frac > 0.40:
            charge += 0.10 * n
        if mods.get("ps"):
            # PS thioate is anionic but slightly less than phosphodiester
            charge *= 0.92
        return round(charge, 1)

    def _hydrodynamic_radius(self, mw_Da: float) -> float:
        """
        Empirical scaling: Rh [nm] = 0.0534 × MW^0.333
        Reference: Nkodo et al., Electrophoresis 2001.
        """
        return round(0.0534 * (mw_Da ** 0.333), 3)

    def _nuclease_stability(self, seq: str, mods: Dict, gc: float) -> float:
        """
        Nuclease stability score ∈ [0, 1].
        Baseline: unmodified DNA ~ 0.20–0.40 (GC-dependent).
        2'-F  : +0.30 (RNase A resistance)
        LNA   : +0.40 (backbone rigidity, ↑Tm)
        PEG   : +0.10 (steric shielding)
        PS    : +0.25 (nuclease resistant backbone)  [NEW]
        2'-OMe: +0.20 (2'-OH replacement)            [NEW]
        GalNAc: +0.10 (minor, bulky conjugate)       [NEW]
        Chol  : +0.15 (lipid anchoring)              [NEW]
        """
        h     = self.config["pk_heuristics"]
        base  = 0.20 + 0.20 * gc
        bonus = 0.0
        if mods.get("fluoro_2"):    bonus += h["fluoro_stability_bonus"]
        if mods.get("lna"):         bonus += h["lna_stability_bonus"]
        if mods.get("peg"):         bonus += 0.10
        if mods.get("ps"):          bonus += h["ps_stability_bonus"]
        if mods.get("ome"):         bonus += h["ome_stability_bonus"]
        if mods.get("galnac"):      bonus += h["galnac_stability_bonus"]
        if mods.get("cholesterol"): bonus += h["cholesterol_stability_bonus"]
        return round(min(1.0, base + bonus), 4)


# ══════════════════════════════════════════════════════════
#  PK PARAMETER PREDICTION
# ══════════════════════════════════════════════════════════

class RuleBasedPKPredictor:
    """
    Physiological heuristic model for PK parameter estimation.

    Scientific basis:
    ─────────────────────────────────────────────────────────
    • Aptamers: predominantly renally eliminated (GFR-driven)
    • MW > 30 kDa: dramatically reduces glomerular filtration
    • PEG:        ↓CL (steric shielding), ↑Vd (hydrodynamic volume)
    • PS backbone: ↑plasma protein binding → ↓renal CL, ↑Vd  [NEW]
    • 2'-OMe:     ↑stability, mild ↓CL                         [NEW]
    • GalNAc:     ASGPR receptor → massive ↑liver Kp, ↓renal CL [NEW]
    • Cholesterol: lipophilic → ↑Vd, ↓CL via protein binding   [NEW]
    • High negative charge: ↓Vd (electrostatic membrane repulsion)
    • GC content: ↑protein binding → ↓free fraction → ↓effective CL
    • LNA/2'-F:   ↑stability → ↑bioavailability
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.cfg    = config
        self.h      = config["pk_heuristics"]
        self.organs = config["organs"]
        self.bw     = config["body_weight_kg"]

    def predict(self, feat: BiophysicalFeatures) -> PKParameters:
        CL_ren = self._renal_cl(feat)
        CL_tot = self._total_cl(feat, CL_ren)
        Vd     = self._volume_of_distribution(feat)
        k_deg  = self._degradation_rate(feat)
        ke     = CL_tot / max(Vd, 1e-9) + k_deg
        t_half = math.log(2) / max(ke, 1e-9)
        perm   = self._tissue_permeability(feat)
        tu_cap = self._tumor_binding(feat)
        F      = self._bioavailability(feat)
        ka     = self._absorption_rate(feat)
        Kp     = self._organ_kp(feat)

        return PKParameters(
            seq_id               = feat.seq_id,
            CL_renal_L_h         = round(CL_ren, 5),
            CL_total_L_h         = round(CL_tot, 5),
            Vd_L                 = round(Vd,     3),
            k_deg_h              = round(k_deg,  6),
            t_half_h             = round(t_half, 3),
            tissue_permeability  = round(perm,   5),
            tumor_binding_cap_nM = round(tu_cap, 2),
            bioavailability_F    = round(F,       4),
            ka_h                 = round(ka,      4),
            organ_Kp             = Kp,
        )

    # ── private predictors ─────────────────────────────────

    def _renal_cl(self, feat: BiophysicalFeatures) -> float:
        """
        GFR-based renal clearance.
        Human GFR ~ 7.2 L/h; freely filtered for MW < 30 kDa.
        """
        h  = self.h
        CL = h["base_renal_CL_L_h"]
        # GC: protein binding ↑ → free fraction ↓
        CL *= 1.0 - h["gc_renal_factor"] * feat.gc_content * 0.30
        # MW cutoff
        if feat.molecular_weight_Da > h["mw_renal_threshold_Da"]:
            ratio = feat.molecular_weight_Da / h["mw_renal_threshold_Da"]
            CL   *= h["mw_renal_penalty"] / ratio
        # modification effects on renal CL
        if feat.is_peg:        CL *= h["peg_cl_reduction"]
        if feat.is_ps:         CL *= (1.0 - h["ps_cl_reduction"])
        if feat.is_ome:        CL *= (1.0 - h["ome_cl_reduction"])
        if feat.is_galnac:     CL *= (1.0 - h["galnac_cl_reduction"])
        if feat.is_cholesterol:CL *= (1.0 - h["cholesterol_cl_reduction"])
        return max(CL, 0.01)

    def _total_cl(self, feat: BiophysicalFeatures, CL_ren: float) -> float:
        """Total CL = renal + hepatic (~15%) + other (~5%)."""
        # GalNAc: hepatic ASGPR-mediated uptake adds hepatic CL component
        hepatic_fraction = 0.20 if feat.is_galnac else 0.20
        return CL_ren * (1.0 + hepatic_fraction)

    def _volume_of_distribution(self, feat: BiophysicalFeatures) -> float:
        """
        Vd: balance between plasma retention and tissue distribution.
        Typical aptamer Vd: 0.3–2.0 L/kg (unmodified).
        High negative charge → electrostatic repulsion → ↓Vd.
        PS, PEG, cholesterol → ↑Vd.
        """
        h      = self.h
        vd_kg  = h["base_vd_L_kg"] + h["length_vd_slope"] * feat.sequence_length
        vd_kg *= 1.0 - 0.20 * feat.gc_content    # GC → structure → less distribution
        if feat.is_peg:         vd_kg *= h["peg_vd_increase"]
        if feat.is_ps:          vd_kg *= h["ps_vd_increase"]
        if feat.is_cholesterol: vd_kg *= h["cholesterol_vd_increase"]
        charge_factor = 1.0 + 0.01 * feat.net_charge_pH74   # negative → reduces Vd
        vd_kg *= max(0.10, charge_factor)
        return max(vd_kg * self.bw, 1.0)

    def _degradation_rate(self, feat: BiophysicalFeatures) -> float:
        """First-order nuclease degradation; stable modifications suppress it."""
        h = self.h
        k = h["base_kdeg_h"] * (1.0 - h["stability_kdeg_factor"] * feat.nuclease_stability_score)
        return max(k, 1e-6)

    def _tissue_permeability(self, feat: BiophysicalFeatures) -> float:
        """Permeability ∝ 1/size, 1/|charge|; aptamers are generally low-permeability."""
        h    = self.h
        perm = h["base_tumor_permeability"]
        perm *= (30.0 / max(feat.sequence_length, 10)) ** 0.5
        perm /= 1.0 + feat.hydrodynamic_radius_nm
        return min(perm, 0.50)

    def _tumor_binding(self, feat: BiophysicalFeatures) -> float:
        """Tumor binding capacity. G-rich (G4) and LNA aptamers → ↑binding."""
        cap = self.h["tumor_binding_capacity_nM"]
        cap *= 1.0 + 0.50 * feat.purine_fraction
        if feat.is_lna: cap *= 1.30
        return cap

    def _bioavailability(self, feat: BiophysicalFeatures) -> float:
        """SC bioavailability F. Modifications reduce pre-systemic degradation."""
        F = 0.65
        if feat.is_fluoro_2: F += 0.10
        if feat.is_lna:      F += 0.08
        if feat.is_ps:       F += 0.06
        if feat.is_ome:      F += 0.04
        return min(F, 0.95)

    def _absorption_rate(self, feat: BiophysicalFeatures) -> float:
        """SC ka [1/h]. Larger molecules → slower uptake. PEG and cholesterol add bulk."""
        ka = 0.30 * (30.0 / max(feat.sequence_length, 10)) ** 0.30
        if feat.is_peg:         ka *= 0.50
        if feat.is_cholesterol: ka *= 0.65
        return max(ka, 0.05)

    def _organ_kp(self, feat: BiophysicalFeatures) -> Dict[str, float]:
        """
        Tissue:plasma partition coefficients with mechanistic corrections.

        Correction hierarchy:
          1. Base charge/size penalty (universal for all organs)
          2. BBB: near-zero (brain)
          3. GalNAc: massive ASGPR-mediated boost (liver only)     [NEW]
          4. Cholesterol: moderate lipophilic boost (muscle, spleen)[NEW]
          5. PS backbone: slight protein-bound tissue retention      [NEW]
          6. Tumor: EPR + nuclease stability bonus
        """
        Kp: Dict[str, float] = {}
        charge_factor = 1.0 / (1.0 + abs(feat.net_charge_pH74) * 0.01)
        size_factor   = 1.0 / (1.0 + feat.hydrodynamic_radius_nm * 0.10)

        for organ, params in self.organs.items():
            kp = params["Kp"] * (0.50 + 0.50 * charge_factor) * size_factor

            if organ == "brain":
                kp *= 0.10                          # BBB exclusion

            elif organ == "liver":
                if feat.is_galnac:
                    kp *= self.h["galnac_liver_kp_multiplier"]   # ASGPR receptor-mediated!
                if feat.is_cholesterol:
                    kp *= 1.30                      # mild lipophilic hepatic uptake

            elif organ == "kidney":
                kp *= 1.50                          # filtration concentration
                if feat.is_ps:
                    kp *= 0.70                      # PS reduces renal tubular accumulation

            elif organ == "tumor":
                kp *= 1.0 + feat.nuclease_stability_score * 0.50  # EPR + stability
                if feat.is_cholesterol:
                    kp *= 1.20                      # lipophilic membrane insertion

            elif organ == "muscle":
                if feat.is_ps:
                    kp *= 1.30                      # PS: protein binding → tissue retention
                if feat.is_cholesterol:
                    kp *= 1.40

            elif organ == "spleen":
                if feat.is_cholesterol:
                    kp *= 1.30                      # liposome-like clearance in spleen

            Kp[organ] = round(max(0.01, kp), 5)

        return Kp


class MLPKPredictor:
    """
    Drop-in ML regression interface (scikit-learn compatible).
    Falls back to RuleBasedPKPredictor when no model is loaded.

    Feature vector (19 dimensions, v2):
      length, MW, GC, charge, ΔG, Rh, stability,
      peg, 2F, lna, ps, ome, galnac, cholesterol,
      purine, AU
    """

    FEATURE_NAMES = [
        "sequence_length", "molecular_weight_Da", "gc_content",
        "net_charge_pH74", "delta_G_kcal_mol", "hydrodynamic_radius_nm",
        "nuclease_stability_score",
        "is_peg", "is_fluoro_2", "is_lna", "is_ps", "is_ome",
        "is_galnac", "is_cholesterol",
        "purine_fraction", "au_content",
    ]

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model = None
        if model_path and Path(model_path).exists():
            import joblib  # type: ignore
            self.model = joblib.load(model_path)
            logger.info(f"ML PK model loaded: {model_path}")

    def to_array(self, feat: BiophysicalFeatures) -> np.ndarray:
        return np.array([getattr(feat, name) for name in self.FEATURE_NAMES], dtype=float)

    def predict(self, feat: BiophysicalFeatures) -> Optional[np.ndarray]:
        if self.model is None:
            return None
        return self.model.predict(self.to_array(feat).reshape(1, -1))


# ══════════════════════════════════════════════════════════
#  COMPARTMENTAL PK MODELS (simple, for reference)
# ══════════════════════════════════════════════════════════

class OneCompartmentModel:
    """
    One-compartment IV bolus or SC absorption model.
    IV: dC/dt = −(CL/Vd + k_deg)·C
    SC: dA/dt = −ka·A;  dC/dt = ka·A/Vd − (CL/Vd + k_deg)·C
    """

    def __init__(self, pk: PKParameters, config: Dict[str, Any]) -> None:
        self.pk  = pk
        self.cfg = config

    def simulate(self) -> Tuple[np.ndarray, np.ndarray]:
        t_max     = self.cfg["t_max_h"]
        n_pts     = self.cfg["n_timepoints"]
        dose_mg   = self.cfg["dose_mg"]
        route     = self.cfg["dose_route"]
        dose_nmol = (dose_mg * 1e6) / 10_000.0
        ke        = self.pk.CL_total_L_h / self.pk.Vd_L + self.pk.k_deg_h
        t_eval    = np.linspace(0, t_max, n_pts)

        if route == "iv":
            C0  = dose_nmol / self.pk.Vd_L
            sol = solve_ivp(lambda t, y: [-ke * y[0]],
                            [0, t_max], [C0], t_eval=t_eval,
                            method="RK45", rtol=1e-8, atol=1e-10)
            return sol.t, sol.y[0]
        else:
            depot0 = dose_nmol * self.pk.bioavailability_F
            def ode(t, y):
                A, C = y
                return [-self.pk.ka_h * A,
                         self.pk.ka_h * A / self.pk.Vd_L - ke * C]
            sol = solve_ivp(ode, [0, t_max], [depot0, 0.0], t_eval=t_eval,
                            method="RK45", rtol=1e-8, atol=1e-10)
            return sol.t, sol.y[1]


# ══════════════════════════════════════════════════════════
#  TMDD MODULE
# ══════════════════════════════════════════════════════════

class TMDDModule:
    """
    Target-Mediated Drug Disposition (Mager–Jusko 2001) in tumor compartment.

    Drug (C) + Receptor (R) ⇌ Complex (RC) → internalization
    dR/dt  = ksyn − kdeg_R·R − kon·C·R + koff·RC
    dRC/dt =                   kon·C·R − koff·RC − kint·RC
    Drug loss = kint × RC
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        tmdd         = config["tmdd"]
        self.enabled = tmdd["enabled"]
        self.kon     = tmdd["kon_nM_h"]
        self.koff    = tmdd["koff_h"]
        self.kint    = tmdd["kint_h"]
        self.R0      = tmdd["receptor_conc_nM"]
        self.kdeg_R  = self.koff * 0.10
        self.ksyn    = self.kdeg_R * self.R0

    def derivatives(self, C: float, R: float, RC: float) -> Tuple[float, float, float]:
        if not self.enabled:
            return 0.0, 0.0, 0.0
        binding    = self.kon * C * R
        unbinding  = self.koff * RC
        internalize= self.kint * RC
        dR  = self.ksyn - self.kdeg_R * R - binding + unbinding
        dRC = binding - unbinding - internalize
        return internalize, dR, dRC


# ══════════════════════════════════════════════════════════
#  PBPK MODEL (PERMEABILITY-LIMITED)
# ══════════════════════════════════════════════════════════

class PBPKModel:
    """
    Physiologically-Based PK model with permeability-limited kinetics.

    v2 upgrade: permeability-limited (vascular ↔ extravascular) per organ,
    matching the Ding et al. 2023 paper's PBPK formulation more closely.

    Per-tissue mass balance (permeability-limited):
      V_v · dC_v/dt = Q_i·(C_plasma − C_v) − PS_i·(C_v − C_ev/PC_i)
      V_ev· dC_ev/dt =                         PS_i·(C_v − C_ev/PC_i) − CL_i·C_ev

    Where:
      C_v   = concentration in vascular sub-compartment
      C_ev  = concentration in extravascular sub-compartment
      PS_i  = permeability-surface area product
      PC_i  = tissue/blood partition coefficient (= Kp)
      Q_i   = blood flow to tissue i

    TMDD is coupled into the tumor vascular compartment.
    """

    ORGAN_ORDER = ["liver", "kidney", "tumor", "muscle", "brain", "spleen"]

    def __init__(self, pk: PKParameters, config: Dict[str, Any]) -> None:
        self.pk         = pk
        self.cfg        = config
        self.organs_cfg = config["organs"]
        self.tmdd       = TMDDModule(config)
        self._build()

    def _build(self) -> None:
        self.V   = {o: self.organs_cfg[o]["volume_L"]       for o in ["plasma"] + self.ORGAN_ORDER}
        self.Q   = {o: self.organs_cfg[o]["blood_flow_L_h"] for o in ["plasma"] + self.ORGAN_ORDER}
        self.CL  = {o: self.organs_cfg[o]["CL_organ_L_h"]   for o in ["plasma"] + self.ORGAN_ORDER}
        self.Kp  = {o: self.pk.organ_Kp.get(o, self.organs_cfg[o]["Kp"])
                    for o in ["plasma"] + self.ORGAN_ORDER}
        self.CL["plasma"] = self.pk.CL_renal_L_h
        self.CL["liver"]  = self.pk.CL_total_L_h * 0.15

        # Permeability-surface area product (PS) per organ [L/h]
        # Estimated as fraction of blood flow; smaller organs or high-MW → lower PS
        perm = self.pk.tissue_permeability
        self.PS = {
            "liver":  self.Q["liver"]  * min(perm * 4.0, 0.80),
            "kidney": self.Q["kidney"] * min(perm * 5.0, 0.90),
            "tumor":  self.Q["tumor"]  * min(perm * 1.5, 0.50),
            "muscle": self.Q["muscle"] * min(perm * 0.8, 0.30),
            "brain":  self.Q["brain"]  * min(perm * 0.1, 0.05),   # BBB
            "spleen": self.Q["spleen"] * min(perm * 3.0, 0.70),
        }
        # Vascular fraction: 10% of organ volume; extravascular: 90%
        self.Vv  = {o: self.V[o] * 0.10 for o in self.ORGAN_ORDER}
        self.Vev = {o: self.V[o] * 0.90 for o in self.ORGAN_ORDER}

    def simulate(self) -> Dict[str, np.ndarray]:
        """
        State vector y:
          [0]          C_plasma
          [1..n]       C_vascular[organ]         (per ORGAN_ORDER)
          [n+1..2n]    C_extravascular[organ]
          [2n+1]       R_tumor  (TMDD receptor)
          [2n+2]       RC_tumor (drug-receptor complex)
          [2n+3]       A_depot  (SC only)
        """
        t_max   = self.cfg["t_max_h"]
        n_pts   = self.cfg["n_timepoints"]
        dose_mg = self.cfg["dose_mg"]
        route   = self.cfg["dose_route"]
        n_org   = len(self.ORGAN_ORDER)

        dose_nmol = (dose_mg * 1e6) / 10_000.0

        if route == "iv":
            y0 = ([dose_nmol / self.V["plasma"]]
                  + [0.0] * n_org         # vascular
                  + [0.0] * n_org         # extravascular
                  + [self.tmdd.R0, 0.0])
        else:
            dose_sc = dose_nmol * self.pk.bioavailability_F
            y0 = ([0.0]
                  + [0.0] * n_org
                  + [0.0] * n_org
                  + [self.tmdd.R0, 0.0, dose_sc])

        t_eval = np.linspace(0, t_max, n_pts)
        pk     = self.pk
        Q      = self.Q
        Kp     = self.Kp
        Vv     = self.Vv
        Vev    = self.Vev
        CL     = self.CL
        PS     = self.PS

        def ode(t: float, y: list) -> list:
            C_plasma = max(y[0], 0.0)
            Cv   = {o: max(y[i + 1],        0.0) for i, o in enumerate(self.ORGAN_ORDER)}
            Cev  = {o: max(y[n_org + i + 1], 0.0) for i, o in enumerate(self.ORGAN_ORDER)}
            R_t  = max(y[2 * n_org + 1], 0.0)
            RC_t = max(y[2 * n_org + 2], 0.0)

            tmdd_loss, dR, dRC = self.tmdd.derivatives(Cv["tumor"], R_t, RC_t)

            # Plasma mass balance: recirculation from all organ vascular compartments
            recirc  = sum(Q[o] * Cv[o]    for o in self.ORGAN_ORDER)
            outflow = sum(Q[o] * C_plasma  for o in self.ORGAN_ORDER)

            if route == "iv":
                input_rate = 0.0
            else:
                A_depot    = max(y[2 * n_org + 3], 0.0)
                input_rate = pk.ka_h * A_depot / self.V["plasma"]

            dC_plasma = ((recirc - outflow) / self.V["plasma"]
                         - CL["plasma"] * C_plasma / self.V["plasma"]
                         - pk.k_deg_h * C_plasma
                         + input_rate)

            dy: list = [0.0] * len(y)
            dy[0] = dC_plasma

            for i, organ in enumerate(self.ORGAN_ORDER):
                cv  = Cv[organ]
                cev = Cev[organ]
                kp  = max(Kp[organ], 1e-9)
                ps  = PS[organ]

                # Permeability-limited exchange
                exchange = ps * (cv - cev / kp)

                dCv  = (Q[organ] * (C_plasma - cv) - exchange
                        - CL.get(organ, 0.0) * cv
                        - pk.k_deg_h * cv * Vv[organ]) / Vv[organ]
                dCev = (exchange - pk.k_deg_h * cev * Vev[organ]) / Vev[organ]

                if organ == "tumor":
                    dCv -= tmdd_loss

                dy[i + 1]        = dCv
                dy[n_org + i + 1] = dCev

            dy[2 * n_org + 1] = dR
            dy[2 * n_org + 2] = dRC
            if route != "iv":
                dy[2 * n_org + 3] = -pk.ka_h * max(y[2 * n_org + 3], 0.0)

            return dy

        sol = solve_ivp(
            ode, [0, t_max], y0, t_eval=t_eval,
            method="LSODA", rtol=1e-6, atol=1e-8, max_step=0.50,
        )
        if not sol.success:
            logger.warning(f"[{pk.seq_id}] ODE solver: {sol.message}")

        # Reconstruct output: total organ concentration = Cv + Cev (volume-weighted)
        result: Dict[str, np.ndarray] = {
            "time":   sol.t,
            "plasma": np.clip(sol.y[0], 0, None),
        }
        for i, organ in enumerate(self.ORGAN_ORDER):
            Cv_arr  = np.clip(sol.y[i + 1],        0, None)
            Cev_arr = np.clip(sol.y[n_org + i + 1], 0, None)
            # Report volume-weighted total concentration in organ
            result[organ] = (Cv_arr * Vv[organ] + Cev_arr * Vev[organ]) / max(self.V[organ], 1e-9)

        result["R_tumor"]  = np.clip(sol.y[2 * n_org + 1], 0, None)
        result["RC_tumor"] = np.clip(sol.y[2 * n_org + 2], 0, None)
        return result


# ══════════════════════════════════════════════════════════
#  PK METRICS
# ══════════════════════════════════════════════════════════

class PKMetricsCalculator:
    """
    Derives pharmacokinetic exposure metrics from PBPK output.

    New in v2:
      - target_auc_nM_h: AUC at user-specified target organ
      - target_selectivity: target_AUC / geometric_mean(off-target_AUC)
      - target_cmax_nM: Cmax at target organ
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.ec50          = config["ec50_nM"]
        self.target_organ  = config.get("target_organ", "liver")

    def compute(self, seq_id: str, res: Dict[str, np.ndarray]) -> PKMetrics:
        t        = res["time"]
        C_plasma = res.get("plasma",  np.zeros_like(t))
        C_liver  = res.get("liver",   np.zeros_like(t))
        C_kidney = res.get("kidney",  np.zeros_like(t))
        C_tumor  = res.get("tumor",   np.zeros_like(t))
        C_spleen = res.get("spleen",  np.zeros_like(t))
        C_muscle = res.get("muscle",  np.zeros_like(t))
        C_brain  = res.get("brain",   np.zeros_like(t))

        target_C = res.get(self.target_organ, np.zeros_like(t))
        target_auc  = self._auc(t, target_C)

        # Off-target organs (all organs except target)
        all_organ_aucs = {
            "liver":  self._auc(t, C_liver),
            "kidney": self._auc(t, C_kidney),
            "tumor":  self._auc(t, C_tumor),
            "spleen": self._auc(t, C_spleen),
            "muscle": self._auc(t, C_muscle),
            "brain":  self._auc(t, C_brain),
        }
        off_target_aucs = [v for k, v in all_organ_aucs.items()
                           if k != self.target_organ and v > 0]
        if off_target_aucs:
            # Geometric mean of off-target AUCs
            geom_mean_off = math.exp(
                sum(math.log(max(v, 1e-12)) for v in off_target_aucs) / len(off_target_aucs)
            )
        else:
            geom_mean_off = 1e-9
        selectivity = target_auc / max(geom_mean_off, 1e-12)

        return PKMetrics(
            seq_id              = seq_id,
            plasma_auc_nM_h     = round(self._auc(t, C_plasma), 3),
            liver_auc_nM_h      = round(all_organ_aucs["liver"],  3),
            kidney_auc_nM_h     = round(all_organ_aucs["kidney"], 3),
            tumor_auc_nM_h      = round(all_organ_aucs["tumor"],  3),
            spleen_auc_nM_h     = round(all_organ_aucs["spleen"], 3),
            muscle_auc_nM_h     = round(all_organ_aucs["muscle"], 3),
            brain_auc_nM_h      = round(all_organ_aucs["brain"],  3),
            target_auc_nM_h     = round(target_auc,               3),
            plasma_cmax_nM      = round(float(C_plasma.max()),    4),
            target_cmax_nM      = round(float(target_C.max()),    4),
            plasma_tmax_h       = round(float(t[np.argmax(C_plasma)]), 3),
            time_above_ec50_h   = round(self._time_above(t, C_plasma, self.ec50), 3),
            target_selectivity  = round(selectivity,              5),
            plasma_t_half_obs_h = round(self._terminal_thalf(t, C_plasma), 3),
            residence_time_h    = round(self._mrt(t, C_plasma),  3),
        )

    @staticmethod
    def _auc(t: np.ndarray, C: np.ndarray) -> float:
        return float(np.trapezoid(np.clip(C, 0, None), t))

    @staticmethod
    def _time_above(t: np.ndarray, C: np.ndarray, threshold: float) -> float:
        above = C >= threshold
        if not np.any(above):
            return 0.0
        dt = np.diff(t)
        return float(np.sum(dt[above[:-1]]))

    @staticmethod
    def _terminal_thalf(t: np.ndarray, C: np.ndarray) -> float:
        C_pos = np.clip(C, 1e-15, None)
        idx   = int(len(t) * 0.50)
        if idx >= len(t) - 2:
            return float("nan")
        try:
            slope, _ = np.polyfit(t[idx:], np.log(C_pos[idx:]), 1)
            return math.log(2) / abs(slope) if slope < 0 else float("nan")
        except Exception:
            return float("nan")

    @staticmethod
    def _mrt(t: np.ndarray, C: np.ndarray) -> float:
        C_pos = np.clip(C, 0, None)
        auc   = float(np.trapezoid(C_pos, t))
        aumc  = float(np.trapezoid(t * C_pos, t))
        return aumc / max(auc, 1e-15)


# ══════════════════════════════════════════════════════════
#  RANKING (TARGET-ORGAN AWARE)
# ══════════════════════════════════════════════════════════

class AptamerRanker:
    """
    Multi-criterion composite scoring — target organ aware.

    v2 scoring formula:
      Score = log₁₊(
          TargetAUC^w_t  ×  Selectivity^w_s  ×  T_above_EC50^w_e
          ──────────────────────────────────────────────────────────
          CL_renal^w_r
      )

    Rationale:
      ↑ TargetAUC    : exposure at the desired treatment organ
      ↑ Selectivity  : target vs. off-target organ selectivity
      ↑ T > EC50     : sustained pharmacodynamic effect
      ↓ CL_renal     : reduced renal burden, longer circulation

    All weights configurable in config["ranking"].
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.w             = config["ranking"]
        self.target_organ  = config.get("target_organ", "liver")

    def rank(
        self,
        aptamers:  List[AptamerRecord],
        features:  List[BiophysicalFeatures],
        pk_params: List[PKParameters],
        metrics:   List[PKMetrics],
    ) -> pd.DataFrame:
        f_map = {f.seq_id: f for f in features}
        p_map = {p.seq_id: p for p in pk_params}
        m_map = {m.seq_id: m for m in metrics}

        rows = []
        for apt in aptamers:
            sid  = apt.seq_id
            f, p, m = f_map.get(sid), p_map.get(sid), m_map.get(sid)
            if not (f and p and m):
                continue
            rows.append({
                "seq_id":             sid,
                "sequence":           apt.sequence,
                "modifications":      apt.mod_summary,
                "composite_score":    round(self._score(p, m), 5),
                "target_organ":       self.target_organ,
                # ── features ────────────────────────────────
                "length":             f.sequence_length,
                "MW_Da":              f.molecular_weight_Da,
                "GC_content":         round(f.gc_content, 3),
                "net_charge":         f.net_charge_pH74,
                "delta_G_kcal_mol":   f.delta_G_kcal_mol,
                "Rh_nm":              f.hydrodynamic_radius_nm,
                "nuclease_stability": round(f.nuclease_stability_score, 3),
                "is_peg":             f.is_peg,
                "is_2F":              f.is_fluoro_2,
                "is_lna":             f.is_lna,
                "is_ps":              f.is_ps,
                "is_ome":             f.is_ome,
                "is_galnac":          f.is_galnac,
                "is_cholesterol":     f.is_cholesterol,
                # ── PK params ────────────────────────────────
                "CL_renal_L_h":       p.CL_renal_L_h,
                "CL_total_L_h":       p.CL_total_L_h,
                "Vd_L":               p.Vd_L,
                "k_deg_h":            p.k_deg_h,
                "t_half_h":           p.t_half_h,
                "bioavailability_F":  p.bioavailability_F,
                # ── exposure metrics ─────────────────────────
                "plasma_AUC_nMh":      m.plasma_auc_nM_h,
                "target_AUC_nMh":      m.target_auc_nM_h,
                "liver_AUC_nMh":       m.liver_auc_nM_h,
                "kidney_AUC_nMh":      m.kidney_auc_nM_h,
                "tumor_AUC_nMh":       m.tumor_auc_nM_h,
                "spleen_AUC_nMh":      m.spleen_auc_nM_h,
                "muscle_AUC_nMh":      m.muscle_auc_nM_h,
                "brain_AUC_nMh":       m.brain_auc_nM_h,
                "plasma_Cmax_nM":      m.plasma_cmax_nM,
                "target_Cmax_nM":      m.target_cmax_nM,
                "plasma_Tmax_h":       m.plasma_tmax_h,
                "T_above_EC50_h":      m.time_above_ec50_h,
                "target_selectivity":  m.target_selectivity,
                "t_half_obs_h":        m.plasma_t_half_obs_h,
                "MRT_h":              m.residence_time_h,
            })

        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
        df.insert(0, "rank", df.index + 1)
        return df

    def _score(self, pk: PKParameters, m: PKMetrics) -> float:
        w        = self.w
        tgt_auc  = max(m.target_auc_nM_h,    1e-9)
        sel      = max(m.target_selectivity,  1e-9)
        t_exp    = max(m.time_above_ec50_h,   1e-9)
        cl_ren   = max(pk.CL_renal_L_h,       1e-9)
        num      = (tgt_auc ** w["target_auc_weight"]
                    * sel    ** w["selectivity_weight"]
                    * t_exp  ** w["exposure_time_weight"])
        denom    = cl_ren ** w["renal_cl_penalty"]
        return math.log1p(num / denom)


# ══════════════════════════════════════════════════════════
#  VISUALIZATION
# ══════════════════════════════════════════════════════════

ORGAN_COLORS = {
    "plasma": "#1f77b4",
    "liver":  "#ff7f0e",
    "kidney": "#2ca02c",
    "tumor":  "#d62728",
    "muscle": "#9467bd",
    "brain":  "#8c564b",
    "spleen": "#e377c2",
}
MOD_COLORS = {
    "peg":         "#4C72B0",
    "fluoro_2":    "#DD8452",
    "lna":         "#55A868",
    "ps":          "#C44E52",
    "ome":         "#8172B2",
    "galnac":      "#937860",
    "cholesterol": "#DA8BC3",
}


class PBPKVisualizer:
    """
    Publication-ready pharmacokinetic plot suite.

    Outputs (v2 new/updated):
      • pk_{seq_id}.png             — full PBPK profile with target-organ focus
      • comparison_profiles.png     — overlaid plasma + target organ curves
      • organ_auc_heatmap.png       — organ AUC heatmap
      • ranking_dashboard.png       — multi-panel screening summary (target-organ aware)
      • modification_radar.png      — radar chart of modifications vs. PK metrics [NEW]
    """

    def __init__(self, config: Dict[str, Any], out: Path) -> None:
        self.cfg          = config
        self.out          = out
        self.dpi          = config["plot_dpi"]
        self.target_organ = config.get("target_organ", "liver")
        out.mkdir(parents=True, exist_ok=True)

    # ── per-aptamer PBPK plot ──────────────────────────────

    def plot_pk_curves(
        self,
        seq_id:   str,
        res:      Dict[str, np.ndarray],
        metrics:  PKMetrics,
        pk:       PKParameters,
        rank:     int,
        sequence: str = "",
        mods:     str = "",
    ) -> Path:
        fig = plt.figure(figsize=(18, 11))
        gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)
        t   = res["time"]

        # ── Main: all compartments ─────────────────────────
        ax = fig.add_subplot(gs[0, :2])
        for organ, color in ORGAN_COLORS.items():
            C = res.get(organ)
            if C is None:
                continue
            lw = 2.5 if organ in ("plasma", self.target_organ) else 1.2
            ls = "--" if organ == "brain" else "-"
            alpha = 1.0 if organ in ("plasma", self.target_organ) else 0.65
            label = organ.capitalize()
            if organ == self.target_organ:
                label += " ★ TARGET"
            ax.plot(t, C, label=label, color=color, lw=lw, ls=ls, alpha=alpha)
        ax.axhline(self.cfg["ec50_nM"], color="gray", ls=":", lw=1.5,
                   label=f"EC50 = {self.cfg['ec50_nM']} nM")
        ax.set_yscale("symlog", linthresh=0.5)
        ax.set_xlabel("Time (h)")
        ax.set_ylabel("Concentration (nM)")
        ax.set_title(f"{seq_id}  [Rank #{rank}] — {self.target_organ.upper()} target",
                     fontweight="bold")
        ax.legend(fontsize=8, ncol=2, loc="upper right")
        ax.grid(True, alpha=0.25)

        # ── Target organ vs kidney (toxicity check) ────────
        ax2 = fig.add_subplot(gs[0, 2])
        C_tgt = res.get(self.target_organ, np.zeros_like(t))
        C_kid = res.get("kidney",           np.zeros_like(t))
        ax2.plot(t, C_tgt, color=ORGAN_COLORS.get(self.target_organ, "#333"),
                 lw=2.2, label=f"{self.target_organ.capitalize()} (target)")
        ax2.plot(t, C_kid, color=ORGAN_COLORS["kidney"],
                 lw=2.2, label="Kidney (safety)", ls="--")
        ax2.set_xlabel("Time (h)")
        ax2.set_ylabel("Concentration (nM)")
        ax2.set_title("Target vs Kidney")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.25)

        # ── AUC bar chart (all organs) ─────────────────────
        ax3 = fig.add_subplot(gs[1, 0])
        aucs = {
            "Plasma":  metrics.plasma_auc_nM_h,
            "Liver":   metrics.liver_auc_nM_h,
            "Kidney":  metrics.kidney_auc_nM_h,
            "Tumor":   metrics.tumor_auc_nM_h,
            "Spleen":  metrics.spleen_auc_nM_h,
            "Muscle":  metrics.muscle_auc_nM_h,
            "Brain":   metrics.brain_auc_nM_h,
        }
        bar_colors = [ORGAN_COLORS.get(k.lower(), "#aaa") for k in aucs]
        bars = ax3.bar(aucs.keys(), aucs.values(), color=bar_colors,
                       edgecolor="k", lw=0.7)
        # Highlight target organ bar
        for bar, label in zip(bars, aucs.keys()):
            if label.lower() == self.target_organ:
                bar.set_edgecolor("black")
                bar.set_linewidth(2.5)
        ax3.set_ylabel("AUC (nM·h)")
        ax3.set_title("Compartment AUC")
        ax3.tick_params(axis="x", rotation=30)
        ax3.grid(True, axis="y", alpha=0.25)

        # ── TMDD state ─────────────────────────────────────
        ax4 = fig.add_subplot(gs[1, 1])
        if "R_tumor" in res:
            ax4.plot(t, res["R_tumor"],  lw=1.5, color="steelblue", label="Free R")
            ax4.plot(t, res["RC_tumor"], lw=1.5, color="firebrick",  label="Complex RC")
        ax4.set_xlabel("Time (h)")
        ax4.set_ylabel("nM")
        ax4.set_title("TMDD — Tumor Receptor")
        ax4.legend()
        ax4.grid(True, alpha=0.25)

        # ── Metrics + modifications box ────────────────────
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.axis("off")
        seq_display = sequence[:28] + "…" if len(sequence) > 28 else sequence
        txt = (
            f"Seq: {seq_display}\n"
            f"Mods: {mods or 'unmodified'}\n"
            f"{'─'*30}\n"
            f"CL_renal : {pk.CL_renal_L_h:.4f} L/h\n"
            f"CL_total : {pk.CL_total_L_h:.4f} L/h\n"
            f"Vd       : {pk.Vd_L:.1f} L\n"
            f"t½       : {pk.t_half_h:.2f} h\n"
            f"k_deg    : {pk.k_deg_h:.5f} /h\n"
            f"F (SC)   : {pk.bioavailability_F:.2f}\n"
            f"{'─'*30}\n"
            f"Plasma AUC     : {metrics.plasma_auc_nM_h:.1f} nM·h\n"
            f"Target AUC     : {metrics.target_auc_nM_h:.1f} nM·h\n"
            f"Target Cmax    : {metrics.target_cmax_nM:.2f} nM\n"
            f"Selectivity    : {metrics.target_selectivity:.3f}\n"
            f"T > EC50       : {metrics.time_above_ec50_h:.1f} h\n"
            f"MRT            : {metrics.residence_time_h:.1f} h"
        )
        ax5.text(0.04, 0.97, txt, transform=ax5.transAxes, fontsize=8,
                 va="top", fontfamily="monospace",
                 bbox=dict(boxstyle="round", fc="lightyellow", alpha=0.85))

        plt.suptitle(f"AptamerPK v2 │ {seq_id} │ Target: {self.target_organ.upper()}",
                     fontsize=13, fontweight="bold", y=1.01)
        fpath = self.out / f"pk_{seq_id}.png"
        plt.savefig(fpath, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return fpath

    # ── comparison overlay ─────────────────────────────────

    def plot_comparison(
        self,
        all_results: List[Dict],
        ranked_df:   pd.DataFrame,
    ) -> Path:
        max_n   = self.cfg["max_plot_aptamers"]
        top_ids = ranked_df["seq_id"].head(max_n).tolist()
        cmap    = plt.cm.tab20(np.linspace(0, 1, len(top_ids)))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

        for item in all_results:
            sid = item["seq_id"]
            if sid not in top_ids:
                continue
            idx   = top_ids.index(sid)
            t     = item["pbpk"]["time"]
            rank  = ranked_df.loc[ranked_df["seq_id"] == sid, "rank"].values[0]
            label = f"#{rank} {sid}"
            color = cmap[idx]
            ax1.plot(t, item["pbpk"]["plasma"],
                     color=color, lw=1.5, label=label)
            ax2.plot(t, item["pbpk"].get(self.target_organ, np.zeros_like(t)),
                     color=color, lw=1.5, label=label)

        ec50 = self.cfg["ec50_nM"]
        for ax in (ax1, ax2):
            ax.axhline(ec50, color="gray", ls=":", lw=1.2, label=f"EC50={ec50} nM")
            ax.set_yscale("symlog", linthresh=0.5)
            ax.set_xlabel("Time (h)")
            ax.legend(fontsize=7, loc="upper right")
            ax.grid(True, alpha=0.25)

        ax1.set_title("Plasma Profiles — Top Candidates", fontsize=12)
        ax1.set_ylabel("Concentration (nM)")
        ax2.set_title(f"{self.target_organ.capitalize()} Profiles — Top Candidates", fontsize=12)
        ax2.set_ylabel("Concentration (nM)")

        plt.suptitle(f"AptamerPK v2 — Cross-Candidate Comparison │ Target: {self.target_organ.upper()}",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        fpath = self.out / "comparison_profiles.png"
        plt.savefig(fpath, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return fpath

    # ── organ AUC heatmap ──────────────────────────────────

    def plot_organ_heatmap(
        self,
        all_results: List[Dict],
        ranked_df:   pd.DataFrame,
    ) -> Path:
        max_n   = min(self.cfg["max_plot_aptamers"], len(ranked_df))
        top_df  = ranked_df.head(max_n)
        seq_ids = top_df["seq_id"].tolist()
        organs  = ["plasma", "liver", "kidney", "tumor", "muscle", "brain", "spleen"]
        res_map = {r["seq_id"]: r for r in all_results}

        matrix = np.zeros((len(seq_ids), len(organs)))
        for i, sid in enumerate(seq_ids):
            r = res_map.get(sid)
            if r is None:
                continue
            t = r["pbpk"]["time"]
            for j, organ in enumerate(organs):
                C = r["pbpk"].get(organ, np.zeros_like(t))
                matrix[i, j] = np.trapezoid(np.clip(C, 0, None), t)

        col_max = matrix.max(axis=0, keepdims=True)
        col_max[col_max == 0] = 1.0
        mat_norm = matrix / col_max

        fig, ax = plt.subplots(figsize=(14, max(4, max_n * 0.55 + 2)))
        im = ax.imshow(mat_norm, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, label="Normalized AUC (per organ)")
        ax.set_xticks(range(len(organs)))
        xlabels = [o.capitalize() + (" ★" if o == self.target_organ else "")
                   for o in organs]
        ax.set_xticklabels(xlabels, fontsize=10)
        ax.set_yticks(range(len(seq_ids)))
        ax.set_yticklabels(
            [f"#{i+1} {s}  [{top_df.iloc[i]['modifications']}]"
             for i, s in enumerate(seq_ids)], fontsize=7)
        ax.set_title(
            f"Organ AUC Distribution — Top Candidates  (★ = target: {self.target_organ})",
            fontsize=12)

        for i in range(len(seq_ids)):
            for j in range(len(organs)):
                val = matrix[i, j]
                fc  = "white" if mat_norm[i, j] > 0.65 else "black"
                ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                        fontsize=6.5, color=fc)

        plt.tight_layout()
        fpath = self.out / "organ_auc_heatmap.png"
        plt.savefig(fpath, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return fpath

    # ── ranking dashboard ──────────────────────────────────

    def plot_ranking_dashboard(self, ranked_df: pd.DataFrame) -> Path:
        df = ranked_df.head(min(30, len(ranked_df)))

        fig, axes = plt.subplots(2, 2, figsize=(18, 11))

        # 1. Composite score bar
        ax = axes[0, 0]
        colors = plt.cm.RdYlGn(np.linspace(0.25, 0.90, len(df)))[::-1]
        ax.barh(range(len(df)), df["composite_score"].values,
                color=colors, edgecolor="k", lw=0.5)
        ax.set_yticks(range(len(df)))
        ax.set_yticklabels(
            [f"#{r} {s}  [{m}]"
             for r, s, m in zip(df["rank"], df["seq_id"], df["modifications"])],
            fontsize=6.5)
        ax.invert_yaxis()
        ax.set_xlabel("Composite Score")
        ax.set_title(f"Aptamer Ranking (target: {self.target_organ})", fontweight="bold")
        ax.grid(True, axis="x", alpha=0.25)

        # 2. Target AUC vs Selectivity scatter
        ax = axes[0, 1]
        sc = ax.scatter(df["target_selectivity"], df["target_AUC_nMh"],
                        c=df["composite_score"], cmap="RdYlGn",
                        s=70, edgecolors="k", lw=0.5, zorder=3)
        plt.colorbar(sc, ax=ax, label="Composite Score")
        ax.set_xlabel(f"Target Selectivity ({self.target_organ} vs off-target)")
        ax.set_ylabel(f"Target AUC — {self.target_organ.capitalize()} (nM·h)")
        ax.set_title("Target Exposure vs Selectivity")
        ax.grid(True, alpha=0.25)

        # 3. Plasma half-life distribution
        ax = axes[1, 0]
        valid_thalf = ranked_df["t_half_h"].dropna()
        if len(valid_thalf) > 0:
            ax.hist(valid_thalf, bins=min(25, len(valid_thalf)),
                    color="steelblue", edgecolor="k", lw=0.5)
        ax.set_xlabel("Predicted Plasma t½ (h)")
        ax.set_ylabel("Count")
        ax.set_title("Half-Life Distribution")
        ax.grid(True, alpha=0.25)

        # 4. GC content vs nuclease stability (coloured by modification)
        ax = axes[1, 1]
        sc2 = ax.scatter(ranked_df["GC_content"], ranked_df["nuclease_stability"],
                         c=ranked_df["composite_score"], cmap="RdYlGn",
                         s=50, edgecolors="k", lw=0.3, alpha=0.85)
        plt.colorbar(sc2, ax=ax, label="Score")
        ax.set_xlabel("GC Content")
        ax.set_ylabel("Nuclease Stability Score")
        ax.set_title("GC Content vs Stability")
        ax.grid(True, alpha=0.25)

        plt.suptitle(
            f"AptamerPK v2 — Screening Dashboard │ Target: {self.target_organ.upper()}",
            fontsize=14, fontweight="bold")
        plt.tight_layout()
        fpath = self.out / "ranking_dashboard.png"
        plt.savefig(fpath, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return fpath

    # ── modification radar chart (NEW) ─────────────────────

    def plot_modification_radar(self, ranked_df: pd.DataFrame) -> Path:
        """
        Radar chart showing how each modification class correlates with
        key PK metrics in the top-30 candidates.
        Shows mean metric values grouped by modification presence.
        """
        df    = ranked_df.head(min(30, len(ranked_df)))
        mods  = ["is_peg", "is_2F", "is_lna", "is_ps", "is_ome", "is_galnac", "is_cholesterol"]
        metrics_cols = [
            "target_AUC_nMh", "target_selectivity", "t_half_h",
            "nuclease_stability", "composite_score",
        ]
        metric_labels = [
            f"{self.target_organ.capitalize()} AUC",
            "Selectivity", "t½ (h)", "Nuc. Stability", "Composite"
        ]
        n_metrics = len(metrics_cols)

        # Normalize each metric to [0,1] for radar
        df_norm = df[metrics_cols].copy()
        for col in metrics_cols:
            col_min = df_norm[col].min()
            col_max = df_norm[col].max()
            rng = max(col_max - col_min, 1e-9)
            df_norm[col] = (df_norm[col] - col_min) / rng

        angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, fontsize=10)
        ax.set_ylim(0, 1)

        colors_radar = list(MOD_COLORS.values())
        for ci, mod in enumerate(mods):
            if mod not in df.columns:
                continue
            subset = df_norm[df[mod] == True]
            if subset.empty:
                continue
            mean_vals = subset[metrics_cols].mean().tolist()
            mean_vals += mean_vals[:1]
            label = mod.replace("is_", "").replace("_", "-")
            ax.plot(angles, mean_vals, "o-", lw=2,
                    color=colors_radar[ci % len(colors_radar)], label=label)
            ax.fill(angles, mean_vals,
                    alpha=0.08, color=colors_radar[ci % len(colors_radar)])

        # Unmodified baseline
        subset_none = df_norm[
            ~df[mods].any(axis=1) if all(m in df.columns for m in mods) else df_norm.index
        ]
        if not subset_none.empty:
            mean_none = subset_none[metrics_cols].mean().tolist()
            mean_none += mean_none[:1]
            ax.plot(angles, mean_none, "s--", lw=1.5, color="gray", label="unmodified")
            ax.fill(angles, mean_none, alpha=0.05, color="gray")

        ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
        ax.set_title(
            f"Modification Profile — PK Metric Radar\n(Top 30, target: {self.target_organ})",
            fontsize=12, fontweight="bold", pad=20)

        plt.tight_layout()
        fpath = self.out / "modification_radar.png"
        plt.savefig(fpath, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return fpath


# ══════════════════════════════════════════════════════════
#  INPUT PARSING  (v2: extended mod keywords)
# ══════════════════════════════════════════════════════════

class InputParser:
    """
    Parses FASTA and CSV formats.

    FASTA header convention:
      >SEQ_ID [mod1] [mod2] …
      SEQUENCE

    CSV format:
      sequence_id, sequence [, modifications]
      modifications is a comma/space-separated string of mod keywords.

    Supported modification keywords (case-insensitive):
      peg / pegylated
      2f / 2'-f / fluoro / fluoro_2 / 2-fluoro
      lna
      ps / phosphorothioate / thioate
      ome / 2'-ome / methyl / methylated
      galnac / gal-nac / galactose
      cholesterol / chol / lipid
    """

    _MOD_MAP = {
        # PEG
        "peg":             "peg",
        "pegylated":       "peg",
        # 2'-Fluoro
        "2f":              "fluoro_2",
        "2'-f":            "fluoro_2",
        "fluoro":          "fluoro_2",
        "fluoro_2":        "fluoro_2",
        "2-fluoro":        "fluoro_2",
        # LNA
        "lna":             "lna",
        # PS backbone
        "ps":              "ps",
        "phosphorothioate":"ps",
        "thioate":         "ps",
        # 2'-OMe
        "ome":             "ome",
        "2'-ome":          "ome",
        "methyl":          "ome",
        "methylated":      "ome",
        # GalNAc
        "galnac":          "galnac",
        "gal-nac":         "galnac",
        "galactose":       "galnac",
        # Cholesterol
        "cholesterol":     "cholesterol",
        "chol":            "cholesterol",
        "lipid":           "cholesterol",
    }

    def parse(self, path: str) -> List[AptamerRecord]:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Input not found: {path}")
        suffix = p.suffix.lower()
        if suffix in (".fasta", ".fa", ".fna"):
            return self._fasta(p)
        if suffix in (".csv", ".tsv"):
            return self._csv(p)
        text = p.read_text()
        return self._fasta(p) if text.lstrip().startswith(">") else self._csv(p)

    def _fasta(self, p: Path) -> List[AptamerRecord]:
        records: List[AptamerRecord] = []
        cur_id, cur_seq, cur_mods = None, [], _default_mods()
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id:
                    records.append(AptamerRecord(
                        seq_id="".join(cur_seq) and cur_id,
                        sequence="".join(cur_seq),
                        modifications=cur_mods,
                    ))
                parts    = line[1:].split()
                cur_id   = parts[0]
                cur_seq  = []
                cur_mods = self._parse_mods(" ".join(parts[1:]).lower())
            else:
                cur_seq.append(line.upper())
        if cur_id:
            records.append(AptamerRecord(
                seq_id=cur_id,
                sequence="".join(cur_seq),
                modifications=cur_mods,
            ))
        return records

    def _csv(self, p: Path) -> List[AptamerRecord]:
        records: List[AptamerRecord] = []
        with open(p, newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                sid = (row.get("sequence_id") or row.get("id") or
                       row.get("name") or f"APT{i:04d}").strip()
                seq = (row.get("sequence") or row.get("seq") or "").strip().upper()
                if not seq:
                    continue
                # Support both 'modifications' column and individual bool columns
                mod_str = row.get("modifications", "").lower()
                mods    = self._parse_mods(mod_str)
                # Also check individual columns like 'peg', 'galnac', etc.
                for kw, mk in [("peg","peg"), ("lna","lna"), ("ps","ps"),
                                ("galnac","galnac"), ("cholesterol","cholesterol"),
                                ("ome","ome")]:
                    val = row.get(kw, "").strip().lower()
                    if val in ("1", "true", "yes", "y", kw):
                        mods[mk] = True
                for kw in ("2f", "fluoro_2", "2'-f"):
                    val = row.get(kw, row.get("fluoro_2", "")).strip().lower()
                    if val in ("1", "true", "yes", "y"):
                        mods["fluoro_2"] = True
                records.append(AptamerRecord(seq_id=sid, sequence=seq, modifications=mods))
        return records

    def _parse_mods(self, s: str) -> Dict[str, bool]:
        mods = _default_mods()
        tokens = s.replace(",", " ").split()
        for tok in tokens:
            tok = tok.strip().lower()
            if tok in self._MOD_MAP:
                mods[self._MOD_MAP[tok]] = True
        return mods


# ══════════════════════════════════════════════════════════
#  PARALLEL SIMULATION
# ══════════════════════════════════════════════════════════

def _simulate_worker(args: Tuple[AptamerRecord, Dict[str, Any]]) -> Optional[Dict]:
    """
    Parallel worker: feature extraction → PK prediction → PBPK → metrics.
    Returns None on failure so the pipeline continues for other aptamers.
    """
    apt, config = args
    try:
        feat    = AptamerFeatureExtractor(config).extract(apt)
        pk      = RuleBasedPKPredictor(config).predict(feat)
        result  = PBPKModel(pk, config).simulate()
        metrics = PKMetricsCalculator(config).compute(apt.seq_id, result)
        return {
            "seq_id":    apt.seq_id,
            "aptamer":   apt,
            "features":  feat,
            "pk_params": pk,
            "pbpk":      result,
            "metrics":   metrics,
        }
    except Exception as exc:
        logger.error(f"[{apt.seq_id}] Simulation failed: {exc}")
        return None


class HighThroughputSimulator:
    """
    Parallel PBPK simulation engine using ProcessPoolExecutor.
    Sequential mode for small batches (≤4) or n_jobs=1.
    """

    def __init__(self, config: Dict[str, Any], n_jobs: int = -1) -> None:
        self.cfg    = config
        self.n_jobs = n_jobs if n_jobs > 0 else max(1, multiprocessing.cpu_count() - 1)

    def run(self, aptamers: List[AptamerRecord]) -> List[Dict]:
        n    = len(aptamers)
        logger.info(f"Simulating {n} aptamers on {self.n_jobs} worker(s) …")
        args = [(apt, self.cfg) for apt in aptamers]

        if n <= 4 or self.n_jobs == 1:
            results = [_simulate_worker(a) for a in args]
        else:
            results = []
            with ProcessPoolExecutor(max_workers=self.n_jobs) as ex:
                futs = {ex.submit(_simulate_worker, a): a[0].seq_id for a in args}
                for fut in as_completed(futs):
                    try:
                        results.append(fut.result(timeout=180))
                    except Exception as e:
                        logger.error(f"Worker crash [{futs[fut]}]: {e}")
                        results.append(None)

        valid = [r for r in results if r is not None]
        logger.info(f"Completed: {len(valid)}/{n}")
        return valid


# ══════════════════════════════════════════════════════════
#  DEMO SEQUENCE GENERATOR  (v2: liver-targeting mods included)
# ══════════════════════════════════════════════════════════

def make_demo_aptamers(n: int = 20, seed: int = 42) -> List[AptamerRecord]:
    """
    Representative demo set:
      • Known aptamers (AS1411, SGC8, Thrombin, VEGF, etc.)
      • Synthetic sequences with diverse v2 modifications
    """
    rng = np.random.default_rng(seed)

    # All modification combinations including new v2 mods
    mods_cycle = [
        {"peg": False, "fluoro_2": False, "lna": False, "ps": False,
         "ome": False, "galnac": False,  "cholesterol": False},
        {"peg": True,  "fluoro_2": False, "lna": False, "ps": False,
         "ome": False, "galnac": False,  "cholesterol": False},
        {"peg": False, "fluoro_2": True,  "lna": False, "ps": False,
         "ome": False, "galnac": False,  "cholesterol": False},
        {"peg": False, "fluoro_2": False, "lna": True,  "ps": False,
         "ome": False, "galnac": False,  "cholesterol": False},
        {"peg": True,  "fluoro_2": True,  "lna": False, "ps": False,
         "ome": False, "galnac": False,  "cholesterol": False},
        # v2 new mods
        {"peg": False, "fluoro_2": False, "lna": False, "ps": True,
         "ome": False, "galnac": False,  "cholesterol": False},
        {"peg": False, "fluoro_2": True,  "lna": False, "ps": True,
         "ome": False, "galnac": False,  "cholesterol": False},
        {"peg": False, "fluoro_2": False, "lna": False, "ps": False,
         "ome": True,  "galnac": False,  "cholesterol": False},
        {"peg": False, "fluoro_2": False, "lna": False, "ps": False,
         "ome": False, "galnac": True,   "cholesterol": False},   # liver targeting!
        {"peg": False, "fluoro_2": True,  "lna": False, "ps": True,
         "ome": False, "galnac": True,   "cholesterol": False},   # liver targeting + stabilized
        {"peg": False, "fluoro_2": False, "lna": False, "ps": False,
         "ome": False, "galnac": False,  "cholesterol": True},
        {"peg": True,  "fluoro_2": True,  "lna": True,  "ps": True,
         "ome": False, "galnac": False,  "cholesterol": False},
    ]

    known = {
        "SGC8":          "ATCTAACTGCTGCGCCGCCGGGAAAATACTGTACGGTTAGAT",  # paper aptamer!
        "AS1411":        "GGTGGTGGTGGTTGTGGTGGTGGTGG",
        "Thrombin_G4":   "GGTTGGTGTGGTTGG",
        "VEGF165":       "CAGGCTACGGCACGTAGAGCATCACCATGATCCTG",
        "EpCAM":         "CACTACAGAGGTTGCGTCTGTCCCACGTTGTCATGGGGGGTTGGCCTG",
        "MUC1":          "GCAGTTGATCCTTTGGATACCCTGG",
        "Nucleolin_G4":  "GGTGGTGGTGGTGGTGGTGGTGG",
        "PDGF_BB":       "CAGGCTACGGCACGTAGAGCATCACCATGATCCTGTCCAGACCTATGCG",
        "Tenascin_C":    "GGTAGAATTAGAGCTTGTTCTTGGCTGATATTGAATTTGATTGTAGCTCG",
        "HB5_HER2":      "AACCGCCCAAATCCCTAAGAGTCTGCACTTGTCATTTTGTGGAAATGG",
    }

    apts: List[AptamerRecord] = []
    for i, (sid, seq) in enumerate(known.items()):
        apts.append(AptamerRecord(
            seq_id=sid,
            sequence=seq,
            modifications=mods_cycle[i % len(mods_cycle)].copy(),
        ))

    bases   = list("ATGC")
    weights = [0.18, 0.18, 0.40, 0.24]
    lengths = rng.integers(15, 85, size=n)
    for i, L in enumerate(lengths):
        seq  = "".join(rng.choice(bases, p=weights, size=L))
        mods = mods_cycle[i % len(mods_cycle)].copy()
        apts.append(AptamerRecord(
            seq_id=f"SYN_{i+1:04d}",
            sequence=seq,
            modifications=mods,
        ))

    return apts


# ══════════════════════════════════════════════════════════
#  MASTER PIPELINE
# ══════════════════════════════════════════════════════════

class AptamerPKPipeline:
    """
    Orchestrates the complete v2 screening pipeline:
      1. Parse input sequences + modifications
      2. Extract biophysical features (parallel)
      3. Predict PK parameters (rule-based heuristics)
      4. Run full PBPK simulations (permeability-limited LSODA)
      5. Compute exposure metrics (target-organ aware)
      6. Rank candidates (target-organ composite score)
      7. Generate visualizations (including modification radar)
      8. Export CSV tables and plots
    """

    def __init__(self, config: Dict[str, Any], n_jobs: int = -1) -> None:
        self.cfg       = config
        self.out       = Path(config["output_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.parser    = InputParser()
        self.simulator = HighThroughputSimulator(config, n_jobs)
        self.ranker    = AptamerRanker(config)
        self.viz       = PBPKVisualizer(config, self.out)

    def run(
        self,
        input_path: Optional[str] = None,
        n_demo:     int            = 20,
    ) -> pd.DataFrame:
        self._banner()

        # ─ 1. Input ──────────────────────────────────────
        if input_path:
            logger.info(f"Loading sequences: {input_path}")
            aptamers = self.parser.parse(input_path)
        else:
            logger.info(f"No input file — generating {n_demo} demo sequences")
            aptamers = make_demo_aptamers(n=n_demo, seed=self.cfg["random_seed"])
        logger.info(f"Total sequences: {len(aptamers)}")

        # ─ 2-5. Parallel simulation ───────────────────────
        results = self.simulator.run(aptamers)
        if not results:
            logger.error("All simulations failed — check input sequences.")
            return pd.DataFrame()

        # ─ 6. Ranking ─────────────────────────────────────
        logger.info("Ranking candidates …")
        apts     = [r["aptamer"]   for r in results]
        features = [r["features"]  for r in results]
        pk_list  = [r["pk_params"] for r in results]
        metrics  = [r["metrics"]   for r in results]
        ranked   = self.ranker.rank(apts, features, pk_list, metrics)

        # ─ 7. Visualizations ──────────────────────────────
        logger.info("Generating plots …")
        top_ids = set(ranked["seq_id"].head(self.cfg["max_plot_aptamers"]))
        for res in results:
            if res["seq_id"] in top_ids:
                rk   = int(ranked.loc[ranked["seq_id"] == res["seq_id"], "rank"].values[0])
                mods = res["aptamer"].mod_summary
                self.viz.plot_pk_curves(
                    seq_id   = res["seq_id"],
                    res      = res["pbpk"],
                    metrics  = res["metrics"],
                    pk       = res["pk_params"],
                    rank     = rk,
                    sequence = res["aptamer"].sequence,
                    mods     = mods,
                )
        self.viz.plot_comparison(results, ranked)
        self.viz.plot_organ_heatmap(results, ranked)
        self.viz.plot_ranking_dashboard(ranked)
        self.viz.plot_modification_radar(ranked)

        # ─ 8. Export ──────────────────────────────────────
        ranked.to_csv(self.out / "ranked_candidates.csv", index=False)
        pd.DataFrame([asdict(f) for f in features]).to_csv(
            self.out / "biophysical_features.csv", index=False)
        pd.DataFrame([{k: v for k, v in asdict(p).items() if k != "organ_Kp"}
                      for p in pk_list]).to_csv(
            self.out / "pk_parameters.csv", index=False)

        # ─ Console summary ────────────────────────────────
        target = self.cfg.get("target_organ", "liver")
        cols = ["rank", "seq_id", "modifications", "composite_score",
                "target_AUC_nMh", "target_selectivity",
                "T_above_EC50_h", "CL_renal_L_h", "t_half_obs_h"]
        cols = [c for c in cols if c in ranked.columns]
        print("\n" + "═" * 80)
        print(f"  TOP-10 RANKED APTAMER CANDIDATES  [Target: {target.upper()}]")
        print("═" * 80)
        print(ranked[cols].head(10).to_string(index=False))
        print("═" * 80)
        logger.info(f"Results saved → {self.out.absolute()}")
        return ranked

    @staticmethod
    def _banner() -> None:
        print("""
╔══════════════════════════════════════════════════════════════════════════╗
║         AptamerPK v2 — In Silico Pharmacokinetic Screener               ║
║  Sequence → Features → PK Params → PBPK → Ranking (target-organ aware)  ║
║  New: GalNAc / PS / 2'-OMe / Cholesterol | Permeability-limited PBPK   ║
╚══════════════════════════════════════════════════════════════════════════╝""")


# ══════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════

def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aptamerpk",
        description="AptamerPK v2: In silico aptamer PK/PBPK screening — organ-targeted",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples
────────
  python aptamerpk.py                                          # demo, liver target
  python aptamerpk.py --target_organ tumor                     # tumor drug mode
  python aptamerpk.py --input aptamers.fasta --target_organ liver
  python aptamerpk.py --input aptamers.csv   --target_organ kidney --ec50 30
  python aptamerpk.py --n_demo 50 --n_jobs 4 --target_organ liver --no_tmdd
  python aptamerpk.py --input seq.fa --route sc --t_max 96 --dose 5

Valid target organs: {', '.join(VALID_TARGET_ORGANS)}

CSV modification column (modifications):
  peg / 2f / lna / ps / ome / galnac / cholesterol  (comma-separated)
  Example row:  APT001,ATCGATCG,"galnac,ps"
        """,
    )
    p.add_argument("--input",        type=str,  default=None,
                   help="FASTA or CSV file of aptamer sequences")
    p.add_argument("--config",       type=str,  default=None,
                   help="Optional YAML config file")
    p.add_argument("--output",       type=str,  default="aptamerpk_output",
                   help="Output directory  [default: aptamerpk_output]")
    p.add_argument("--target_organ", type=str,  default="liver",
                   choices=VALID_TARGET_ORGANS,
                   help=f"Target organ for ranking  [default: liver]")
    p.add_argument("--n_jobs",       type=int,  default=-1,
                   help="Parallel workers  [default: auto]")
    p.add_argument("--n_demo",       type=int,  default=20,
                   help="Synthetic demo sequences when no --input  [default: 20]")
    p.add_argument("--t_max",        type=float, default=None,
                   help="Simulation duration in hours  [default: 72]")
    p.add_argument("--dose",         type=float, default=None,
                   help="Dose in mg  [default: 10]")
    p.add_argument("--route",        choices=["iv", "sc"], default=None,
                   help="Dosing route: iv | sc  [default: iv]")
    p.add_argument("--ec50",         type=float, default=None,
                   help="EC50 in nM for T>EC50 metric  [default: 50]")
    p.add_argument("--no_tmdd",      action="store_true",
                   help="Disable TMDD module")
    p.add_argument("--log_level",    choices=["DEBUG", "INFO", "WARNING"],
                   default="INFO")
    return p


def main(argv: Optional[List[str]] = None) -> pd.DataFrame:
    args   = build_cli().parse_args(argv)
    global logger
    logger = _setup_logger(args.log_level)

    cfg = load_config(args.config)
    cfg["output_dir"]    = args.output
    cfg["target_organ"]  = args.target_organ

    if args.t_max:    cfg["t_max_h"]        = args.t_max
    if args.dose:     cfg["dose_mg"]         = args.dose
    if args.route:    cfg["dose_route"]      = args.route
    if args.ec50:     cfg["ec50_nM"]         = args.ec50
    if args.no_tmdd:  cfg["tmdd"]["enabled"] = False

    if args.target_organ not in VALID_TARGET_ORGANS:
        logger.error(f"Invalid target organ: {args.target_organ}. "
                     f"Choose from: {VALID_TARGET_ORGANS}")
        sys.exit(1)

    pipeline = AptamerPKPipeline(cfg, n_jobs=args.n_jobs)
    return pipeline.run(input_path=args.input, n_demo=args.n_demo)


if __name__ == "__main__":
    main()
