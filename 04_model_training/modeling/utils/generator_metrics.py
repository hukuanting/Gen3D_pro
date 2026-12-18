from __future__ import annotations

from collections import Counter
from typing import Iterable


def is_valid_dna_sequence(seq: str, min_len: int = 1, max_len: int = 4096, allow_n: bool = False) -> bool:
    seq = str(seq or "").strip().upper()
    if not (int(min_len) <= len(seq) <= int(max_len)):
        return False
    valid = {"A", "C", "G", "T"} | ({"N"} if allow_n else set())
    return bool(seq) and all(ch in valid for ch in seq)


def distinct_n(sequences: Iterable[str], n: int) -> float:
    grams = []
    total = 0
    for seq in sequences:
        seq = str(seq or "").strip().upper()
        if len(seq) < n:
            continue
        local = [seq[i : i + n] for i in range(len(seq) - n + 1)]
        grams.extend(local)
        total += len(local)
    if total <= 0:
        return 0.0
    return float(len(set(grams))) / float(total)


def compute_sequence_metrics(
    sequences: list[str],
    min_len: int = 1,
    max_len: int = 4096,
    allow_n: bool = False,
) -> dict[str, float]:
    if not sequences:
        return {
            "seq_validity": 0.0,
            "seq_unique_frac": 0.0,
            "seq_distinct_1": 0.0,
            "seq_distinct_2": 0.0,
            "seq_mean_len": 0.0,
            "seq_median_len": 0.0,
        }
    seqs = [str(s or "").strip().upper() for s in sequences]
    valid_mask = [is_valid_dna_sequence(s, min_len=min_len, max_len=max_len, allow_n=allow_n) for s in seqs]
    valid = [s for s, ok in zip(seqs, valid_mask) if ok]
    lengths = sorted(len(s) for s in seqs if s)
    if not lengths:
        mean_len = 0.0
        median_len = 0.0
    else:
        mean_len = float(sum(lengths)) / float(len(lengths))
        mid = len(lengths) // 2
        if len(lengths) % 2 == 1:
            median_len = float(lengths[mid])
        else:
            median_len = 0.5 * float(lengths[mid - 1] + lengths[mid])
    return {
        "seq_validity": float(sum(valid_mask)) / float(len(seqs)),
        "seq_unique_frac": float(len(set(seqs))) / float(len(seqs)),
        "seq_distinct_1": distinct_n(valid, 1),
        "seq_distinct_2": distinct_n(valid, 2),
        "seq_mean_len": mean_len,
        "seq_median_len": median_len,
    }


def summarize_scorer_outputs(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {
            "scorer_compat_mean": 0.0,
            "scorer_compat_median": 0.0,
            "scorer_kd_mean": 0.0,
            "scorer_kd_median": 0.0,
        }
    compat = sorted(float(r.get("compatibility_score", 0.0)) for r in rows)
    kd = sorted(float(r.get("kd_proxy", 0.0)) for r in rows)

    def _median(vals: list[float]) -> float:
        if not vals:
            return 0.0
        mid = len(vals) // 2
        if len(vals) % 2 == 1:
            return float(vals[mid])
        return 0.5 * float(vals[mid - 1] + vals[mid])

    return {
        "scorer_compat_mean": float(sum(compat)) / float(len(compat)),
        "scorer_compat_median": _median(compat),
        "scorer_kd_mean": float(sum(kd)) / float(len(kd)),
        "scorer_kd_median": _median(kd),
    }


def compute_specificity_scores(
    compatibility_score: float,
    kd_proxy: float = 0.0,
    offtarget_max_compatibility: float = 0.0,
    offtarget_weight: float = 1.0,
    kd_weight: float = 0.0,
) -> dict[str, float]:
    compat = float(compatibility_score)
    kd = float(kd_proxy)
    off_max = float(offtarget_max_compatibility)
    margin = compat - float(offtarget_weight) * off_max
    ranking = margin - float(kd_weight) * kd
    return {
        "offtarget_max_compatibility": off_max,
        "specificity_margin": margin,
        "ranking_score": ranking,
    }
