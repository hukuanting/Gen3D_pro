"""
metrics.py
==========
Evaluation metrics for tracking during pretrain and finetune.
"""
from __future__ import annotations
from typing import Dict, List, Tuple
import math

import numpy as np


def compute_pair_accuracy_by_type(
    hard_negative_types: List[str],
    margins: List[float],
) -> Dict[str, Tuple[float, int]]:
    """Compute (accuracy, count) for each hard negative type.

    Args:
        hard_negative_types: List of strings (e.g. 'adsorption_surface')
        margins: List of floats predicting (pos_logit - neg_logit)

    Returns:
        Dict mapping type to (accuracy_float, total_count_int)
    """
    counts: Dict[str, int] = {}
    correct: Dict[str, int] = {}

    for t, m in zip(hard_negative_types, margins):
        counts[t] = counts.get(t, 0) + 1
        if m > 0:
            correct[t] = correct.get(t, 0) + 1

    result = {}
    for t in counts:
        result[t] = (float(correct.get(t, 0)) / float(counts[t]), counts[t])
    return result


def compute_site_vs_hotspot_accuracy(
    type_acc_dict: Dict[str, Tuple[float, int]]
) -> Tuple[float, float, bool]:
    """Isolate structural matching (other_site) vs chemistry matching (hotspot).

    Returns:
        (site_acc, hotspot_acc, warning_flag)
    """
    site_acc = 0.0
    hotspot_acc = 0.0

    if "other_dna_site" in type_acc_dict:
        site_acc = type_acc_dict["other_dna_site"][0]
    if "adsorption_surface" in type_acc_dict:
        hotspot_acc = type_acc_dict["adsorption_surface"][0]

    # Warning flag for shortcut learning if hotspot is much easier than site
    # (e.g., if model just looks for positive charges and ignores structure)
    warning = False
    if hotspot_acc > 0.85 and site_acc < 0.65:
        warning = True

    return site_acc, hotspot_acc, warning


def compute_kd_metrics(
    preds: List[float],
    targets: List[float],
) -> Tuple[float, float]:
    """Compute Pearson correlation and MAE for KD predictions.

    Args:
        preds: predicted (log1p_nm_kd - mean) / std  OR raw log1p depending on caller
        targets: matched target representation
    """
    if len(preds) < 2:
        return 0.0, 0.0

    p_arr = np.array(preds, dtype=np.float32)
    t_arr = np.array(targets, dtype=np.float32)

    mae = float(np.abs(p_arr - t_arr).mean())

    p_mu = p_arr.mean()
    t_mu = t_arr.mean()

    p_std = p_arr.std()
    t_std = t_arr.std()

    if p_std < 1e-6 or t_std < 1e-6:
        return 0.0, mae

    cov = ((p_arr - p_mu) * (t_arr - t_mu)).mean()
    r = float(cov / (p_std * t_std))
    return r, mae
