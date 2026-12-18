#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import logging
import multiprocessing
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from compartments import CONFUSION_MATRIX_ORGANS, PAPER_SUPPORTED_ORGANS, REPORT_ORGAN_ORDER, VALID_TARGET_ORGANS
from normalization import amount_fraction_curve, build_suv_like_outputs
from ode_system import WholeBodyPBPKModel
from parameter_inference import ParameterInferenceEngine
from ranking import rank_aptamers
from visualization import PBPKVisualizer

warnings.filterwarnings("ignore")

ALL_MODS = ["peg", "fluoro_2", "lna", "ps", "ome", "galnac", "cholesterol"]


def _setup_logger(level: str = "INFO") -> logging.Logger:
    log = logging.getLogger("AptamerWholeBodyPBPK")
    log.setLevel(getattr(logging, level, logging.INFO))
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%H:%M:%S"))
        log.addHandler(handler)
    return log


logger = _setup_logger()


DEFAULT_CONFIG: Dict[str, Any] = {
    "t_max_h": 1.0,
    "n_timepoints": 1200,
    "dose_mg": 10.0,
    "dose_route": "iv",
    "random_seed": 42,
    "body_weight_kg": 71.0,
    "target_organ": "tumor",
    "plot_dpi": 150,
    "plot_ymax": None,
    "plot_focus_percentile": 95.0,
    "output_dir": "aptamerpk_output",
    "paper_strict_mode": True,
    "pk_heuristics": {
        "base_kdeg_h": 6.0,
        "stability_kdeg_factor": 4.0,
        "folding_kdeg_factor": 1.4,
        "gquad_kdeg_factor": 1.2,
        "fluoro_stability_bonus": 0.30,
        "lna_stability_bonus": 0.40,
        "ps_stability_bonus": 0.25,
        "ome_stability_bonus": 0.20,
        "galnac_stability_bonus": 0.10,
        "cholesterol_stability_bonus": 0.15,
        "galnac_liver_kp_multiplier": 6.00,
        "base_tumor_permeability": 0.02,
        "tumor_binding_capacity_nM": 1000.0,
        "peg_renal_clearance_factor": 0.08,
        "cholesterol_renal_clearance_factor": 0.35,
        "galnac_renal_clearance_factor": 0.85,
        "peg_fu_factor": 0.85,
        "cholesterol_fu_factor": 0.35,
        "galnac_fu_factor": 0.90,
        "peg_ps_factor": 0.70,
        "cholesterol_ps_factor": 0.82,
        "galnac_liver_ps_factor": 1.25,
        "peg_vd_factor": 1.60,
        "cholesterol_vd_factor": 1.35,
        "gquad_pc_factor": 1.35,
        "gquad_ps_factor": 1.20,
        "gquad_renal_clearance_factor": 0.80,
        "folding_renal_clearance_factor": 0.88,
    },
    "tmdd": {
        "enabled": True,
        "kon_nM_h": 0.001,
        "koff_h": 0.10,
        "kint_h": 0.05,
        "receptor_conc_nM": 100.0,
    },
    "nucleotide_mw": {"A": 313.2, "T": 304.2, "G": 329.2, "C": 289.2, "U": 306.2},
    "phosphate_mw": 79.0,
}


def load_config() -> Dict[str, Any]:
    import copy
    return copy.deepcopy(DEFAULT_CONFIG)


def _default_mods() -> Dict[str, bool]:
    return {m: False for m in ALL_MODS}


@dataclass
class AptamerRecord:
    seq_id: str
    sequence: str
    modifications: Dict[str, bool] = field(default_factory=_default_mods)

    def __post_init__(self) -> None:
        self.sequence = self.sequence.upper().strip()
        for m in ALL_MODS:
            self.modifications.setdefault(m, False)

    @property
    def mod_summary(self) -> str:
        active = [k for k, v in self.modifications.items() if v]
        return ",".join(active) if active else "unmodified"


@dataclass
class BiophysicalFeatures:
    seq_id: str
    sequence_length: int
    molecular_weight_Da: float
    gc_content: float
    net_charge_pH74: float
    delta_G_kcal_mol: float
    hydrodynamic_radius_nm: float
    nuclease_stability_score: float
    is_peg: bool
    is_fluoro_2: bool
    is_lna: bool
    is_ps: bool
    is_ome: bool
    is_galnac: bool
    is_cholesterol: bool
    purine_fraction: float
    pyrimidine_fraction: float
    au_content: float
    g_quad_score: float
    compactness_score: float


@dataclass
class PKParameters:
    seq_id: str
    Vd_L: float
    k_deg_h: float
    bioavailability_F: float
    ka_h: float


class ViennaRNAInterface:
    def __init__(self) -> None:
        self._available = False
        try:
            import RNA  # type: ignore
            self._rna = RNA
            self._available = True
        except ImportError:
            self._available = False

    def fold(self, sequence: str) -> Tuple[str, float]:
        if self._available:
            md = self._rna.md()
            fc = self._rna.fold_compound(sequence, md)
            return fc.mfe()
        n = len(sequence)
        gc_count = sum(1 for c in sequence if c in "GC")
        stem_frac = 0.45 + 0.10 * (gc_count / max(n, 1))
        n_pairs = int(n * stem_frac / 2)
        gc_pairs = int(n_pairs * gc_count / max(n, 1))
        au_pairs = n_pairs - gc_pairs
        n_loops = max(1, n // 15)
        d_g = -3.0 * gc_pairs - 2.0 * au_pairs + 4.0 * n_loops + 3.4
        return "." * n, round(d_g, 2)


class AptamerFeatureExtractor:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.nuc_mw = config["nucleotide_mw"]
        self.phos_mw = config["phosphate_mw"]
        self.folder = ViennaRNAInterface()

    def extract(self, apt: AptamerRecord) -> BiophysicalFeatures:
        seq = apt.sequence
        mods = apt.modifications
        n = len(seq)
        mw = sum(self.nuc_mw.get(c, 313.2) for c in seq) + max(n - 1, 0) * (self.phos_mw - 18.0)
        if mods.get("peg"):
            mw += 20000.0
        if mods.get("fluoro_2"):
            mw += 2.0 * n
        if mods.get("ps"):
            mw += 16.0 * n
        if mods.get("ome"):
            mw += 14.0 * n
        if mods.get("galnac"):
            mw += 600.0
        if mods.get("cholesterol"):
            mw += 386.0
        gc = round(sum(1 for c in seq if c in "GC") / max(n, 1), 4)
        charge = -(n - 1)
        if mods.get("ps"):
            charge *= 0.92
        _, d_g = self.folder.fold(seq)
        rh = round(0.0534 * (mw ** 0.333), 3)
        stab = 0.20 + 0.20 * gc
        h = self.config["pk_heuristics"]
        if mods.get("fluoro_2"):
            stab += h["fluoro_stability_bonus"]
        if mods.get("lna"):
            stab += h["lna_stability_bonus"]
        if mods.get("peg"):
            stab += 0.10
        if mods.get("ps"):
            stab += h["ps_stability_bonus"]
        if mods.get("ome"):
            stab += h["ome_stability_bonus"]
        if mods.get("galnac"):
            stab += h["galnac_stability_bonus"]
        if mods.get("cholesterol"):
            stab += h["cholesterol_stability_bonus"]
        pur = sum(1 for c in seq if c in "AG") / max(n, 1)
        au = sum(1 for c in seq if c in "ATU") / max(n, 1)
        g_quad_score = self._g_quad_score(seq)
        compactness = min(1.0, max(0.0, (-d_g / max(n, 1)) / 3.0))
        return BiophysicalFeatures(
            seq_id=apt.seq_id,
            sequence_length=n,
            molecular_weight_Da=round(mw, 1),
            gc_content=gc,
            net_charge_pH74=round(charge, 1),
            delta_G_kcal_mol=d_g,
            hydrodynamic_radius_nm=rh,
            nuclease_stability_score=round(min(1.0, stab), 4),
            is_peg=mods.get("peg", False),
            is_fluoro_2=mods.get("fluoro_2", False),
            is_lna=mods.get("lna", False),
            is_ps=mods.get("ps", False),
            is_ome=mods.get("ome", False),
            is_galnac=mods.get("galnac", False),
            is_cholesterol=mods.get("cholesterol", False),
            purine_fraction=round(pur, 4),
            pyrimidine_fraction=round(1.0 - pur, 4),
            au_content=round(au, 4),
            g_quad_score=round(g_quad_score, 4),
            compactness_score=round(compactness, 4),
        )

    def _g_quad_score(self, seq: str) -> float:
        g_count = seq.count("G")
        g_fraction = g_count / max(len(seq), 1)
        run_score = 0.0
        for motif, weight in (("GGG", 0.20), ("GGGG", 0.35), ("GGGGG", 0.45)):
            run_score += seq.count(motif) * weight
        raw = 0.8 * g_fraction + run_score / max(len(seq) / 6.0, 1.0)
        return min(1.0, raw)


class RuleBasedPKPredictor:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.cfg = config
        self.h = config["pk_heuristics"]

    def predict(self, feat: BiophysicalFeatures) -> PKParameters:
        vd_l_kg = 0.3 + 0.015 * feat.sequence_length
        vd_l_kg *= 1.0 - 0.20 * feat.gc_content
        if feat.is_peg:
            vd_l_kg *= self.h["peg_vd_factor"]
        if feat.is_ps:
            vd_l_kg *= 1.40
        if feat.is_cholesterol:
            vd_l_kg *= self.h["cholesterol_vd_factor"]
        vd_l = max(vd_l_kg * self.cfg["body_weight_kg"], 1.0)
        k_deg = max(
            self.h["base_kdeg_h"]
            * np.exp(
                -self.h["stability_kdeg_factor"] * feat.nuclease_stability_score
                - self.h["folding_kdeg_factor"] * feat.compactness_score
                - self.h["gquad_kdeg_factor"] * feat.g_quad_score
            ),
            1e-4,
        )
        bioavailability = 0.65 + 0.10 * feat.is_fluoro_2 + 0.08 * feat.is_lna + 0.06 * feat.is_ps + 0.04 * feat.is_ome
        ka = 0.30 * (30.0 / max(feat.sequence_length, 10)) ** 0.30
        if feat.is_peg:
            ka *= 0.50
        if feat.is_cholesterol:
            ka *= 0.65
        return PKParameters(feat.seq_id, round(vd_l, 3), round(k_deg, 6), round(min(bioavailability, 0.95), 4), round(max(ka, 0.05), 4))


class InputParser:
    _MOD_MAP = {
        "peg": "peg",
        "pegylated": "peg",
        "2f": "fluoro_2",
        "2'-f": "fluoro_2",
        "fluoro": "fluoro_2",
        "fluoro_2": "fluoro_2",
        "2-fluoro": "fluoro_2",
        "lna": "lna",
        "ps": "ps",
        "phosphorothioate": "ps",
        "thioate": "ps",
        "ome": "ome",
        "2'-ome": "ome",
        "methyl": "ome",
        "methylated": "ome",
        "galnac": "galnac",
        "gal-nac": "galnac",
        "galactose": "galnac",
        "cholesterol": "cholesterol",
        "chol": "cholesterol",
        "lipid": "cholesterol",
    }

    def parse(self, path: str) -> List[AptamerRecord]:
        p = Path(path)
        if p.suffix.lower() in (".fasta", ".fa", ".fna"):
            return self._fasta(p)
        return self._csv(p)

    def _fasta(self, p: Path) -> List[AptamerRecord]:
        records: List[AptamerRecord] = []
        cur_id: Optional[str] = None
        cur_seq: List[str] = []
        cur_mods = _default_mods()
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id:
                    records.append(AptamerRecord(cur_id, "".join(cur_seq), cur_mods))
                parts = line[1:].split()
                cur_id = parts[0]
                cur_seq = []
                cur_mods = self._parse_mods(" ".join(parts[1:]).lower())
            else:
                cur_seq.append(line.upper())
        if cur_id:
            records.append(AptamerRecord(cur_id, "".join(cur_seq), cur_mods))
        return records

    def _csv(self, p: Path) -> List[AptamerRecord]:
        records: List[AptamerRecord] = []
        with open(p, newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                sid = (row.get("sequence_id") or row.get("id") or row.get("name") or f"APT{i:04d}").strip()
                seq = (row.get("sequence") or row.get("seq") or "").strip().upper()
                if not seq:
                    continue
                mods = self._parse_mods((row.get("modifications") or "").lower())
                for kw in ("peg", "lna", "ps", "ome", "galnac", "cholesterol", "fluoro_2"):
                    val = (row.get(kw) or "").strip().lower()
                    if val in ("1", "true", "yes", "y", kw):
                        mods[kw] = True
                records.append(AptamerRecord(sid, seq, mods))
        return records

    def _parse_mods(self, s: str) -> Dict[str, bool]:
        mods = _default_mods()
        for token in s.replace(",", " ").split():
            mapped = self._MOD_MAP.get(token.strip().lower())
            if mapped:
                mods[mapped] = True
        return mods


def make_demo_aptamers(n: int = 8, seed: int = 42) -> List[AptamerRecord]:
    rng = np.random.default_rng(seed)
    known = {
        "SGC8": "ATCTAACTGCTGCGCCGCCGGGAAAATACTGTACGGTTAGAT",
        "AS1411": "GGTGGTGGTGGTTGTGGTGGTGGTGG",
        "Thrombin_G4": "GGTTGGTGTGGTTGG",
        "VEGF165": "CAGGCTACGGCACGTAGAGCATCACCATGATCCTG",
    }
    cycle = [
        _default_mods(),
        {"peg": True, "fluoro_2": False, "lna": False, "ps": False, "ome": False, "galnac": False, "cholesterol": False},
        {"peg": False, "fluoro_2": True, "lna": False, "ps": True, "ome": False, "galnac": False, "cholesterol": False},
        {"peg": False, "fluoro_2": False, "lna": False, "ps": False, "ome": False, "galnac": True, "cholesterol": False},
    ]
    out: List[AptamerRecord] = []
    for i, (sid, seq) in enumerate(known.items()):
        out.append(AptamerRecord(sid, seq, cycle[i % len(cycle)].copy()))
    for i in range(n):
        seq = "".join(rng.choice(list("ATGC"), size=int(rng.integers(18, 70))))
        out.append(AptamerRecord(f"SYN_{i+1:04d}", seq, cycle[i % len(cycle)].copy()))
    return out


def _simulate_worker(args: Tuple[AptamerRecord, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    apt, config = args
    try:
        feat = AptamerFeatureExtractor(config).extract(apt)
        pk = RuleBasedPKPredictor(config).predict(feat)
        inferred = ParameterInferenceEngine(config).infer_from_features(feat)
        sim = WholeBodyPBPKModel(pk, inferred, config).simulate()
        suv = build_suv_like_outputs(sim.concentrations_nM, sim.metadata["dose_nmol"], pk.Vd_L)
        amounts = {
            "bladder": amount_fraction_curve(sim.amount_states_nmol["bladder_nmol"], sim.metadata["dose_nmol"]),
            "gallbladder": amount_fraction_curve(sim.amount_states_nmol["gallbladder_nmol"], sim.metadata["dose_nmol"]),
        }
        return {"seq_id": apt.seq_id, "aptamer": apt, "features": feat, "pk": pk, "inference": inferred, "simulation": sim, "suv_like": suv, "amount_fractions": amounts}
    except Exception as exc:
        logger.error("[%s] Simulation failed: %s", apt.seq_id, exc)
        return None


class AptamerPBPKPipeline:
    def __init__(self, config: Dict[str, Any], n_jobs: int = -1) -> None:
        self.cfg = config
        self.n_jobs = n_jobs if n_jobs > 0 else max(1, multiprocessing.cpu_count() - 1)
        self.out_dir = Path(config["output_dir"])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.parser = InputParser()
        self.visualizer = PBPKVisualizer(
            self.out_dir,
            dpi=config["plot_dpi"],
            plot_ymax=config.get("plot_ymax"),
            plot_focus_percentile=config.get("plot_focus_percentile", 95.0),
        )

    def run(self, input_path: Optional[str] = None, n_demo: int = 8) -> pd.DataFrame:
        aptamers = self.parser.parse(input_path) if input_path else make_demo_aptamers(n_demo, self.cfg["random_seed"])
        args = [(apt, self.cfg) for apt in aptamers]
        if len(aptamers) <= 4 or self.n_jobs == 1:
            results = [_simulate_worker(a) for a in args]
        else:
            results = []
            with ProcessPoolExecutor(max_workers=self.n_jobs) as ex:
                futs = {ex.submit(_simulate_worker, a): a[0].seq_id for a in args}
                for fut in as_completed(futs):
                    results.append(fut.result())
        valid = [r for r in results if r is not None]
        ranked = rank_aptamers(valid, self.cfg["target_organ"])
        for item in valid:
            self.visualizer.plot_sequence_windows(item["seq_id"], item["suv_like"], item["simulation"].amount_states_nmol, item["simulation"].metadata["dose_nmol"])
        auc_df = self._export(valid, ranked)
        self.visualizer.plot_auc_confusion_matrix(auc_df)
        return ranked

    def _export(self, results: List[Dict[str, Any]], ranked: pd.DataFrame) -> pd.DataFrame:
        ranked.to_csv(self.out_dir / "ranked_candidates.csv", index=False)
        pd.DataFrame([asdict(r["features"]) for r in results]).to_csv(self.out_dir / "biophysical_features.csv", index=False)
        pd.DataFrame([asdict(r["pk"]) for r in results]).to_csv(self.out_dir / "pk_parameters.csv", index=False)
        rows = []
        prov_rows = []
        note_rows = []
        matrix_rows = []
        for item in results:
            t = item["suv_like"]["time"]
            for organ in REPORT_ORGAN_ORDER:
                if organ in ("bladder", "gallbladder"):
                    continue
                curve = item["suv_like"].get(organ)
                if curve is not None:
                    rows.append(
                        {
                            "seq_id": item["seq_id"],
                            "organ": organ,
                            "auc_suv_h": float(np.trapezoid(curve, t)),
                            "cmax_suv": float(np.max(curve)),
                            "support_class": "paper_supported" if organ in PAPER_SUPPORTED_ORGANS else "extension",
                            "provenance": item["simulation"].metadata["provenance"].get(organ, "paper_or_reported"),
                        }
                    )
            for organ in CONFUSION_MATRIX_ORGANS:
                if organ == "bladder":
                    auc_value = float(np.trapezoid(item["amount_fractions"]["bladder"], t))
                    auc_kind = "amount_fraction_auc_h"
                else:
                    curve = item["suv_like"].get(organ)
                    if curve is None:
                        continue
                    auc_value = float(np.trapezoid(curve, t))
                    auc_kind = "suv_like_auc_h"
                matrix_rows.append(
                    {
                        "seq_id": item["seq_id"],
                        "organ": organ,
                        "auc_value": auc_value,
                        "auc_kind": auc_kind,
                        "support_class": "paper_supported" if organ in PAPER_SUPPORTED_ORGANS else "extension",
                    }
                )
            for organ, prov in item["simulation"].metadata["provenance"].items():
                prov_rows.append(
                    {
                        "seq_id": item["seq_id"],
                        "organ": organ,
                        "support_class": "paper_supported" if organ in PAPER_SUPPORTED_ORGANS else "extension",
                        "provenance": prov,
                    }
                )
            for note in item["inference"].notes:
                note_rows.append({"seq_id": item["seq_id"], "note": note})
        pd.DataFrame(rows).to_csv(self.out_dir / "suv_summary.csv", index=False)
        pd.DataFrame(prov_rows).to_csv(self.out_dir / "parameter_provenance.csv", index=False)
        pd.DataFrame(note_rows).to_csv(self.out_dir / "model_notes.csv", index=False)
        matrix_df = pd.DataFrame(matrix_rows)
        matrix_df.to_csv(self.out_dir / "organ_auc_confusion_matrix.csv", index=False)
        return matrix_df


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aptamerpk", description="Whole-body aptamer PBPK simulator with 0-60 min SUV-like outputs.")
    p.add_argument("--input", type=str, default=None, help="FASTA or CSV file of aptamer sequences")
    p.add_argument("--output", type=str, default="aptamerpk_output", help="Output directory")
    p.add_argument("--target_organ", type=str, default="tumor", choices=VALID_TARGET_ORGANS)
    p.add_argument("--n_jobs", type=int, default=-1)
    p.add_argument("--n_demo", type=int, default=8)
    p.add_argument("--t_max", type=float, default=None, help="Simulation duration in hours; default is 1.0 (0-60 min focus)")
    p.add_argument("--plot_ymax", type=float, default=None, help="Manual upper y-limit for SUV_like plots")
    p.add_argument("--plot_focus_percentile", type=float, default=95.0, help="Auto-focus y-limit percentile when --plot_ymax is not set")
    p.add_argument("--dose", type=float, default=None)
    p.add_argument("--route", choices=["iv", "sc"], default=None)
    p.add_argument("--no_tmdd", action="store_true")
    p.add_argument("--log_level", choices=["DEBUG", "INFO", "WARNING"], default="INFO")
    return p


def main(argv: Optional[List[str]] = None) -> pd.DataFrame:
    args = build_cli().parse_args(argv)
    global logger
    logger = _setup_logger(args.log_level)
    cfg = load_config()
    cfg["output_dir"] = args.output
    cfg["target_organ"] = args.target_organ
    if args.t_max is not None:
        cfg["t_max_h"] = args.t_max
    cfg["plot_ymax"] = args.plot_ymax
    cfg["plot_focus_percentile"] = args.plot_focus_percentile
    if args.dose is not None:
        cfg["dose_mg"] = args.dose
    if args.route is not None:
        cfg["dose_route"] = args.route
    if args.no_tmdd:
        cfg["tmdd"]["enabled"] = False
    ranked = AptamerPBPKPipeline(cfg, n_jobs=args.n_jobs).run(input_path=args.input, n_demo=args.n_demo)
    if not ranked.empty:
        cols = ["rank", "seq_id", "modifications", "target_auc_suv_h", "kidney_auc_suv_h", "tumor_auc_suv_h", "composite_score"]
        print(ranked[cols].head(10).to_string(index=False))
    return ranked


if __name__ == "__main__":
    main()
