"""Pure, testable scientific contracts used by the exhibition interface."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


FINAL_SPR_EVIDENCE = {
    "paper_1": {"candidate_id": "E1-1", "apparent_kd_nm": 3.13, "five_concentration_kd_nm": 31.20},
    "paper_2": {"candidate_id": "E1-2", "apparent_kd_nm": 2.10, "five_concentration_kd_nm": 25.80},
    "paper_3": {"candidate_id": "E1-3", "apparent_kd_nm": 27.40, "five_concentration_kd_nm": 28.00},
    "paper_4": {"candidate_id": "E2-1", "apparent_kd_nm": 2.07, "five_concentration_kd_nm": 23.40},
    "paper_5": {"candidate_id": "E2-2", "apparent_kd_nm": 2.22, "five_concentration_kd_nm": 34.50},
    "paper_6": {"candidate_id": "E2-3", "apparent_kd_nm": 1.92, "five_concentration_kd_nm": 23.80},
}


@dataclass(frozen=True)
class ActiveDesignInputs:
    """The complete, mode-specific input contract for one design run.

    Keeping this selection pure prevents a reference/demo protein from leaking
    into the manual-residue workflow (or vice versa).
    """

    strategy: str
    protein_path: str | None
    complex_path: str | None
    residue_keys: str

    @property
    def ready(self) -> bool:
        if not self.protein_path:
            return False
        if self.strategy == "complex":
            return bool(self.complex_path)
        return bool(self.residue_keys.strip())


def resolve_design_inputs(
    strategy: str,
    *,
    auto_protein_path: str | None,
    auto_complex_path: str | None,
    manual_protein_path: str | None,
    manual_residue_keys: str | None,
) -> ActiveDesignInputs:
    """Resolve only the inputs owned by the selected site-definition mode."""

    if strategy == "complex":
        return ActiveDesignInputs(
            strategy="complex",
            protein_path=auto_protein_path,
            complex_path=auto_complex_path,
            residue_keys="",
        )
    if strategy == "manual":
        return ActiveDesignInputs(
            strategy="manual",
            protein_path=manual_protein_path,
            complex_path=None,
            residue_keys=(manual_residue_keys or "").strip(),
        )
    raise ValueError(f"Unsupported design strategy: {strategy}")


def attach_final_spr_evidence(structure_metrics: pd.DataFrame) -> pd.DataFrame:
    """Join final-thesis candidate IDs and both explicitly labelled SPR fits."""

    evidence = pd.DataFrame.from_dict(FINAL_SPR_EVIDENCE, orient="index").rename_axis("paper_id").reset_index()
    selected = structure_metrics[structure_metrics["paper_id"].isin(evidence["paper_id"])].copy()
    merged = selected.merge(evidence, on="paper_id", how="inner", validate="one_to_one")
    if len(merged) != len(FINAL_SPR_EVIDENCE):
        raise ValueError("Final SPR cohort is incomplete or contains duplicate paper IDs.")
    return merged.sort_values("paper_id", key=lambda values: values.str.extract(r"(\d+)")[0].astype(int)).reset_index(drop=True)


def sequence_max_run(sequence: str) -> int:
    sequence = str(sequence).upper()
    if not sequence:
        return 0
    longest = current = 1
    for left, right in zip(sequence, sequence[1:]):
        current = current + 1 if left == right else 1
        longest = max(longest, current)
    return longest


def filter_developable_candidates(
    df: pd.DataFrame,
    *,
    min_len: int,
    max_len: int,
    gc_min: float,
    gc_max: float,
    max_homopolymer: int,
    top_k: int,
) -> pd.DataFrame:
    """Apply predeclared sequence gates without changing upstream ranking order."""

    if "sequence" not in df.columns:
        return pd.DataFrame()
    out = df.copy()
    out["sequence"] = out["sequence"].astype(str).str.upper().str.replace(r"[^ACGTN]", "", regex=True)
    out["candidate_length"] = out["sequence"].str.len()
    out["gc_fraction"] = out["sequence"].map(
        lambda seq: (seq.count("G") + seq.count("C")) / max(len(seq), 1)
    )
    out["max_homopolymer_run"] = out["sequence"].map(sequence_max_run)
    out["ambiguous_bases"] = out["sequence"].str.count("N")
    out["passes_developability"] = (
        out["candidate_length"].between(int(min_len), int(max_len))
        & out["gc_fraction"].between(float(gc_min), float(gc_max))
        & (out["max_homopolymer_run"] <= int(max_homopolymer))
        & (out["ambiguous_bases"] == 0)
    )
    return out[out["passes_developability"]].head(int(top_k)).reset_index(drop=True)
