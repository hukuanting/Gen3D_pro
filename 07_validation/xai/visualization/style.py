"""Shared figure style helpers for XAI renderers.

設計原因：
- spec 要求所有繪圖邏輯集中管理，pipeline 不應該硬寫 rcParams。
- 所有 renderer 共用 dpi、字體、spine、輸出格式，後續只需修改本檔。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DPI = 300


def set_publication_style() -> None:
    """Apply project-level publication defaults for static XAI figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": FIG_DPI,
            "savefig.dpi": FIG_DPI,
        }
    )


def save_figure(fig, output_stem: str | Path, formats: Iterable[str] = ("pdf", "png")) -> list[Path]:
    """Save a matplotlib figure to one or more formats.

    Args:
        fig: matplotlib Figure。
        output_stem: 不含副檔名的輸出路徑；若傳入含副檔名，也會改用 stem。
        formats: 例如 ("pdf", "png")。

    Returns:
        實際寫出的檔案路徑列表。
    """
    path = Path(output_stem)
    if path.suffix:
        path = path.with_suffix("")
    path.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        out = path.with_suffix(f".{str(fmt).lstrip('.')}")
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
        written.append(out)
    plt.close(fig)
    return written


def significance_label(p_value: float | None) -> str:
    """Map p-value to a compact significance label."""
    if p_value is None:
        return ""
    try:
        p = float(p_value)
    except Exception:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""
