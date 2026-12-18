from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def auc(time_h: np.ndarray, curve: np.ndarray) -> float:
    return float(np.trapezoid(np.clip(curve, 0.0, None), time_h))


def rank_aptamers(results: List[Dict], target_organ: str) -> pd.DataFrame:
    rows = []
    for item in results:
        suv = item["suv_like"]
        t = suv["time"]
        target_auc = auc(t, suv.get(target_organ, np.zeros_like(t)))
        kidney_auc = auc(t, suv.get("kidney", np.zeros_like(t)))
        liver_auc = auc(t, suv.get("liver", np.zeros_like(t)))
        tumor_auc = auc(t, suv.get("tumor", np.zeros_like(t)))
        bladder_burden = auc(t, item["amount_fractions"]["bladder"])
        score = np.log1p(target_auc) / max(1e-9, 1.0 + 0.25 * kidney_auc + 0.15 * liver_auc + bladder_burden)
        rows.append(
            {
                "seq_id": item["seq_id"],
                "modifications": item["aptamer"].mod_summary,
                "target_organ": target_organ,
                "target_auc_suv_h": target_auc,
                "kidney_auc_suv_h": kidney_auc,
                "liver_auc_suv_h": liver_auc,
                "tumor_auc_suv_h": tumor_auc,
                "bladder_amount_auc_h": bladder_burden,
                "composite_score": float(score),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df
