from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from compartments import CONFUSION_MATRIX_ORGANS, EXTENSION_ORGANS, REPORT_ORGAN_ORDER
from normalization import amount_fraction_curve

MATRIX_SCALE_LOWER_PERCENTILE = 2.0
MATRIX_SCALE_UPPER_PERCENTILE = 98.0
MATRIX_CMAP = "magma"


ORGAN_COLORS = {
    "aorta": "#1f77b4",
    "venous": "#6baed6",
    "heart": "#ef3b2c",
    "lung": "#31a354",
    "liver": "#e6550d",
    "kidney": "#2ca25f",
    "spleen": "#756bb1",
    "stomach": "#636363",
    "pancreas": "#9ecae1",
    "bone": "#969696",
    "muscle": "#74c476",
    "tumor": "#cb181d",
}


class PBPKVisualizer:
    def __init__(
        self,
        out_dir: Path,
        dpi: int = 150,
        plot_ymax: float | None = None,
        plot_focus_percentile: float = 95.0,
    ) -> None:
        self.out_dir = out_dir
        self.dpi = dpi
        self.plot_ymax = plot_ymax
        self.plot_focus_percentile = plot_focus_percentile
        self.out_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _auc_pivot(auc_df):
        pivot = auc_df.pivot(index="seq_id", columns="organ", values="auc_value")
        pivot = pivot.reindex(columns=[o for o in CONFUSION_MATRIX_ORGANS if o in pivot.columns])
        return pivot.fillna(0.0)

    @staticmethod
    def _format_auc_value(value: float) -> str:
        if value >= 100.0:
            return f"{value:.0f}"
        if value >= 10.0:
            return f"{value:.1f}"
        if value >= 1.0:
            return f"{value:.2f}"
        if value >= 0.01:
            return f"{value:.3f}"
        return f"{value:.1e}"

    @classmethod
    def _scale_values_from_reference(cls, values: np.ndarray, scale_reference=None) -> np.ndarray:
        if scale_reference is None:
            return values.reshape(-1)

        references = scale_reference if isinstance(scale_reference, (list, tuple)) else [scale_reference]
        arrays = []
        for ref in references:
            if hasattr(ref, "empty"):
                if ref.empty:
                    continue
                arrays.append(cls._auc_pivot(ref).to_numpy(dtype=float).reshape(-1))
            else:
                arrays.append(np.asarray(ref, dtype=float).reshape(-1))
        return np.concatenate(arrays) if arrays else values.reshape(-1)

    @classmethod
    def _log_auc_display(cls, values: np.ndarray, scale_reference=None) -> tuple[np.ndarray, float, float]:
        raw_values = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        display_values = np.log1p(np.clip(raw_values, 0.0, None))

        reference_values = cls._scale_values_from_reference(raw_values, scale_reference)
        reference_display = np.log1p(np.clip(np.asarray(reference_values, dtype=float), 0.0, None))
        reference_display = reference_display[np.isfinite(reference_display)]
        if reference_display.size == 0:
            return display_values, 0.0, 1.0

        vmin = float(np.percentile(reference_display, MATRIX_SCALE_LOWER_PERCENTILE))
        vmax = float(np.percentile(reference_display, MATRIX_SCALE_UPPER_PERCENTILE))
        if np.isclose(vmin, vmax):
            vmin = float(np.min(reference_display))
            vmax = float(np.max(reference_display))
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-6
        return display_values, vmin, vmax

    def plot_sequence_windows(
        self,
        seq_id: str,
        suv_curves: Dict[str, np.ndarray],
        amount_states_nmol: Dict[str, np.ndarray],
        dose_nmol: float,
    ) -> Dict[str, Path]:
        early = self._plot(seq_id, suv_curves, amount_states_nmol, dose_nmol, 0.0, 1.0, f"pk_{seq_id}_early.png")
        return {"early": early}

    def plot_auc_confusion_matrix(
        self,
        auc_df,
        *,
        title: str = "13-Organ AUC Confusion Matrix",
        filename: str = "organ_auc_confusion_matrix.png",
        scale_reference=None,
    ) -> Path:
        if auc_df.empty:
            return self.out_dir / filename

        pivot = self._auc_pivot(auc_df)

        values = pivot.to_numpy(dtype=float)
        display_values, vmin, vmax = self._log_auc_display(values, scale_reference)

        fig, ax = plt.subplots(figsize=(max(12, 0.9 * display_values.shape[1] + 4), max(4, 0.55 * display_values.shape[0] + 3)))
        fig.patch.set_facecolor("#111827")
        ax.set_facecolor("#111827")
        cmap = plt.get_cmap(MATRIX_CMAP)
        norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
        im = ax.imshow(
            display_values,
            aspect="auto",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
        )
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("log1p(raw AUC), shared robust scale", fontsize=12, color="#e5e7eb")
        cbar.ax.tick_params(labelsize=10, colors="#e5e7eb")

        xlabels = []
        for organ in pivot.columns:
            if organ == "bladder":
                xlabels.append("bladder")
            elif organ in EXTENSION_ORGANS:
                xlabels.append(f"{organ}\n[ext]")
            else:
                xlabels.append(organ)
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels(xlabels, rotation=30, ha="right", fontsize=10, color="#e5e7eb")
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels(list(pivot.index), fontsize=10, color="#e5e7eb")
        ax.set_title(title, fontsize=14, color="#f8fafc", pad=14)
        ax.set_xticks(np.arange(-0.5, len(pivot.columns), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(pivot.index), 1), minor=True)
        ax.grid(which="minor", color="#f8fafc", alpha=0.20, linewidth=0.5)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(axis="both", colors="#e5e7eb")

        for i in range(display_values.shape[0]):
            for j in range(display_values.shape[1]):
                raw_value = float(values[i, j])
                rgba = cmap(norm(float(display_values[i, j])))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                text_color = "black" if luminance > 0.55 else "white"
                ax.text(j, i, self._format_auc_value(raw_value), ha="center", va="center", fontsize=7, fontweight="bold", color=text_color)

        plt.tight_layout()
        out = self.out_dir / filename
        plt.savefig(out, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return out

    def _plot(
        self,
        seq_id: str,
        suv_curves: Dict[str, np.ndarray],
        amount_states_nmol: Dict[str, np.ndarray],
        dose_nmol: float,
        start_h: float,
        end_h: float,
        filename: str,
    ) -> Path:
        time_h = suv_curves["time"]
        mask = (time_h >= start_h) & (time_h <= end_h)
        x = time_h[mask] * 60.0 if end_h <= 1.0 else time_h[mask]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        for organ in REPORT_ORGAN_ORDER:
            if organ in ("bladder", "gallbladder"):
                continue
            curve = suv_curves.get(organ)
            if curve is None:
                continue
            is_extension = organ in EXTENSION_ORGANS
            ax1.plot(
                x,
                curve[mask],
                lw=2.2 if organ in ("aorta", "kidney", "liver", "tumor") else 1.4,
                alpha=0.95 if organ in ("aorta", "kidney", "liver", "tumor") else 0.7,
                color=ORGAN_COLORS.get(organ, "#444444"),
                ls="--" if is_extension else "-",
                label=f"{organ} [ext]" if is_extension else organ,
            )
        ax1.set_ylabel("SUV_like (a.u.)", fontsize=16)
        ax1.set_title(f"{seq_id}  {'0-60 min' if end_h <= 1.0 else '0-72 h'}", fontsize=16)
        ymax = self._compute_focus_ymax(suv_curves, mask)
        if ymax is not None:
            ax1.set_ylim(0.0, ymax)
        ax1.grid(True, alpha=0.25)
        ax1.legend(ncol=4, fontsize=16, loc="upper right")

        bladder = amount_fraction_curve(amount_states_nmol["bladder_nmol"], dose_nmol)
        gb = amount_fraction_curve(amount_states_nmol["gallbladder_nmol"], dose_nmol)
        ax2.plot(x, bladder[mask], color="#31a354", lw=2.0, label="bladder amount / dose")
        ax2.plot(x, gb[mask], color="#fd8d3c", lw=2.0, label="gallbladder amount / dose")
        ax2.set_ylabel("Amount Fraction", fontsize=16)
        ax2.set_xlabel("Time (min)" if end_h <= 1.0 else "Time (h)", fontsize=16)
        ax2.grid(True, alpha=0.25)
        ax2.legend(fontsize=16, loc="upper left")

        out = self.out_dir / filename
        plt.tight_layout()
        plt.savefig(out, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return out

    def _compute_focus_ymax(self, suv_curves: Dict[str, np.ndarray], mask: np.ndarray) -> float | None:
        if self.plot_ymax is not None and self.plot_ymax > 0:
            return float(self.plot_ymax)

        values = []
        for organ in REPORT_ORGAN_ORDER:
            if organ in ("bladder", "gallbladder"):
                continue
            curve = suv_curves.get(organ)
            if curve is None:
                continue
            organ_vals = np.asarray(curve[mask], dtype=float)
            organ_vals = organ_vals[np.isfinite(organ_vals)]
            organ_vals = organ_vals[organ_vals > 0]
            if organ_vals.size:
                values.append(organ_vals)

        if not values:
            return None

        merged = np.concatenate(values)
        ymax = float(np.percentile(merged, self.plot_focus_percentile))
        raw_max = float(np.max(merged))
        if ymax <= 0:
            return raw_max if raw_max > 0 else None
        return min(raw_max, ymax * 1.15)
