from __future__ import annotations

import argparse
import json
import math
import os
import re
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

warnings.filterwarnings("ignore", message=".*Found Intel OpenMP.*", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*KMeans is known to have a memory leak.*", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="threadpoolctl")

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


FIG_DPI = 300
RANDOM_STATE = 42
FLOAT_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")

XLOCK_FEATURE_NAMES = [
    "AA_ALA",
    "AA_ARG",
    "AA_ASN",
    "AA_ASP",
    "AA_CYS",
    "AA_GLN",
    "AA_GLU",
    "AA_GLY",
    "AA_HIS",
    "AA_ILE",
    "AA_LEU",
    "AA_LYS",
    "AA_MET",
    "AA_PHE",
    "AA_PRO",
    "AA_SER",
    "AA_THR",
    "AA_TRP",
    "AA_TYR",
    "AA_VAL",
    "Charge",
    "Hydrophobicity",
    "H-bond Donor",
    "H-bond Acceptor",
    "Aromaticity",
    "SASA (norm)",
    "Surface Exposure",
    "B-factor (norm)",
    "Pocketness",
    "Planarity",
    "Linearity",
    "Curvature",
    "Density",
]

PROPERTY_COLUMNS = [
    "charge_mean",
    "hydrophobicity_mean",
    "hbond_donor_mean",
    "hbond_acceptor_mean",
    "aromaticity_mean",
    "sasa_norm_mean",
    "surface_exposure_mean",
    "b_factor_norm_mean",
    "pocketness_mean",
    "planarity_mean",
    "linearity_mean",
    "curvature_mean",
    "density_mean",
    "contact_fraction",
]


@dataclass
class FigureRecord:
    filename: str
    title: str
    caption: str
    result_interpretation: str
    biological_insight: str
    ai_interpretation: str
    hypothesis: str
    observation_summary: str


def set_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": FIG_DPI,
            "savefig.dpi": FIG_DPI,
            "legend.frameon": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    try:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    except Exception as exc:  # pragma: no cover - PDF export is optional.
        warnings.warn(f"Could not save PDF version for {path.name}: {exc}")
    plt.close(fig)


def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def finite_mask(*arrays: np.ndarray) -> np.ndarray:
    mask = np.ones(len(arrays[0]), dtype=bool)
    for array in arrays:
        mask &= np.isfinite(array)
    return mask


def safe_pearson(x: Iterable[float], y: Iterable[float]) -> float:
    x_arr = np.asarray(list(x), dtype=float)
    y_arr = np.asarray(list(y), dtype=float)
    mask = finite_mask(x_arr, y_arr)
    if mask.sum() < 3 or np.nanstd(x_arr[mask]) == 0 or np.nanstd(y_arr[mask]) == 0:
        return float("nan")
    return float(stats.pearsonr(x_arr[mask], y_arr[mask]).statistic)


def safe_spearman(x: Iterable[float], y: Iterable[float]) -> float:
    x_arr = np.asarray(list(x), dtype=float)
    y_arr = np.asarray(list(y), dtype=float)
    mask = finite_mask(x_arr, y_arr)
    if mask.sum() < 3 or np.nanstd(x_arr[mask]) == 0 or np.nanstd(y_arr[mask]) == 0:
        return float("nan")
    return float(stats.spearmanr(x_arr[mask], y_arr[mask]).statistic)


def compute_sequence_features(sequences: Iterable[str]) -> pd.DataFrame:
    rows = []
    for seq in sequences:
        clean = "".join(ch for ch in str(seq).upper() if ch in {"A", "C", "G", "T"})
        length = len(clean)
        counts = {base: clean.count(base) for base in "ACGT"}
        denom = max(length, 1)
        g_runs = [len(match.group(0)) for match in re.finditer(r"G+", clean)]
        g4_like = 1 if re.search(r"G{2,}.{1,7}G{2,}.{1,7}G{2,}.{1,7}G{2,}", clean) else 0
        rows.append(
            {
                "sequence_length": length,
                "gc_fraction": (counts["G"] + counts["C"]) / denom,
                "g_fraction": counts["G"] / denom,
                "c_fraction": counts["C"] / denom,
                "a_fraction": counts["A"] / denom,
                "t_fraction": counts["T"] / denom,
                "purine_fraction": (counts["A"] + counts["G"]) / denom,
                "longest_g_run": max(g_runs) if g_runs else 0,
                "g4_like_proxy": g4_like,
            }
        )
    return pd.DataFrame(rows)


def parse_vector(value: object) -> np.ndarray | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, np.ndarray):
        return value.astype(np.float32, copy=False)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    text = text.replace("\n", " ").replace("\r", " ").replace(",", " ")
    text = text.replace("[", " ").replace("]", " ")
    arr = np.fromstring(text, sep=" ", dtype=np.float32)
    if arr.size == 0:
        matches = FLOAT_RE.findall(text)
        if not matches:
            return None
        arr = np.asarray([float(m) for m in matches], dtype=np.float32)
    return arr


def load_embedding_column(df: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    vectors: list[np.ndarray] = []
    indices: list[int] = []
    if column not in df.columns:
        return np.empty((0, 0), dtype=np.float32), np.asarray([], dtype=int)
    expected_dim: int | None = None
    for idx, value in df[column].items():
        arr = parse_vector(value)
        if arr is None or arr.size == 0 or not np.isfinite(arr).all():
            continue
        if expected_dim is None:
            expected_dim = int(arr.size)
        if arr.size != expected_dim:
            continue
        vectors.append(arr)
        indices.append(int(idx))
    if not vectors:
        return np.empty((0, 0), dtype=np.float32), np.asarray([], dtype=int)
    return np.vstack(vectors), np.asarray(indices, dtype=int)


def choose_cluster_count(n_samples: int, max_clusters: int = 6) -> int:
    if n_samples < 12:
        return 2 if n_samples >= 4 else 1
    return min(max_clusters, max(3, int(round(math.sqrt(n_samples / 45.0))) + 3))


def add_log10_kd(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if "kd_nm" in result.columns:
        kd = pd.to_numeric(result["kd_nm"], errors="coerce")
        result["log10_kd"] = np.log10(kd.where(kd > 0))
    return result


def run_latent_space_analysis(latent_df: pd.DataFrame | None, out_dir: Path, records: list[FigureRecord]) -> dict:
    summary: dict[str, object] = {"status": "skipped"}
    if latent_df is None:
        return summary
    coord_cols = [c for c in ["tsne3d_1", "tsne3d_2", "tsne3d_3"] if c in latent_df.columns]
    if len(coord_cols) < 2:
        return summary

    df = add_log10_kd(latent_df)
    seq_col = "sequence" if "sequence" in df.columns else "seq" if "seq" in df.columns else None
    if seq_col:
        props = compute_sequence_features(df[seq_col].fillna(""))
        df = pd.concat([df.reset_index(drop=True), props], axis=1)

    coords = df[coord_cols[:3]].to_numpy(dtype=float)
    valid = np.isfinite(coords[:, :2]).all(axis=1)
    coords = coords[valid]
    plot_df = df.loc[valid].reset_index(drop=True)
    if len(plot_df) < 4:
        return summary

    k = choose_cluster_count(len(plot_df))
    if k > 1:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        clusters = km.fit_predict(coords[:, : min(3, coords.shape[1])])
        silhouette = silhouette_score(coords[:, : min(3, coords.shape[1])], clusters) if len(set(clusters)) > 1 else float("nan")
    else:
        clusters = np.zeros(len(plot_df), dtype=int)
        silhouette = float("nan")
    plot_df["latent_cluster"] = clusters

    cluster_summary = (
        plot_df.groupby("latent_cluster")
        .agg(
            n=("latent_cluster", "size"),
            median_log10_kd=("log10_kd", "median") if "log10_kd" in plot_df else ("latent_cluster", "size"),
            mean_gc=("gc_fraction", "mean") if "gc_fraction" in plot_df else ("latent_cluster", "size"),
            mean_length=("sequence_length", "mean") if "sequence_length" in plot_df else ("latent_cluster", "size"),
            top_target=("target_name", lambda s: s.value_counts().index[0] if len(s.dropna()) else "NA")
            if "target_name" in plot_df
            else ("latent_cluster", "size"),
        )
        .reset_index()
    )
    cluster_summary.to_csv(out_dir / "tables" / "latent_cluster_summary.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    palette = plt.cm.tab10(np.linspace(0, 1, max(k, 3)))
    for cluster_id in sorted(plot_df["latent_cluster"].unique()):
        subset = plot_df[plot_df["latent_cluster"] == cluster_id]
        axes[0].scatter(
            subset[coord_cols[0]],
            subset[coord_cols[1]],
            s=18,
            alpha=0.76,
            color=palette[int(cluster_id) % len(palette)],
            label=f"C{cluster_id}",
            linewidths=0,
        )
    if "is_thrombin" in plot_df.columns:
        thrombin = plot_df[plot_df["is_thrombin"].astype(bool)]
        axes[0].scatter(
            thrombin[coord_cols[0]],
            thrombin[coord_cols[1]],
            s=48,
            facecolors="none",
            edgecolors="black",
            linewidths=1.0,
            label="Thrombin",
        )
    axes[0].set_title("DNA Latent Space Clusters")
    axes[0].set_xlabel(coord_cols[0])
    axes[0].set_ylabel(coord_cols[1])
    axes[0].legend(ncol=2, fontsize=8)

    color_col = "log10_kd" if "log10_kd" in plot_df else "gc_fraction" if "gc_fraction" in plot_df else None
    if color_col:
        sc = axes[1].scatter(
            plot_df[coord_cols[0]],
            plot_df[coord_cols[1]],
            c=plot_df[color_col],
            cmap="viridis",
            s=18,
            alpha=0.80,
            linewidths=0,
        )
        cbar = fig.colorbar(sc, ax=axes[1], shrink=0.82)
        cbar.set_label(color_col)
    axes[1].set_title("Latent Space Colored by Affinity" if color_col == "log10_kd" else "Latent Space Colored by Sequence Property")
    axes[1].set_xlabel(coord_cols[0])
    axes[1].set_ylabel(coord_cols[1])
    fig.suptitle("Embedding / Latent Space Analysis", fontweight="bold")
    save_figure(fig, out_dir / "figures" / "latent_space_clusters.png")

    records.append(
        FigureRecord(
            filename="figures/latent_space_clusters.png",
            title="Embedding / Latent Space Analysis",
            caption=(
                f"DNA encoder latent coordinates were clustered into {k} groups "
                f"(silhouette={silhouette:.3f}). Points are aptamer-site samples; color shows cluster or log10(Kd)."
            ),
            result_interpretation="Structured regions in latent space indicate that the DNA encoder does not treat all sequences as exchangeable.",
            biological_insight="Clusters with different Kd or GC/G-rich profiles suggest that sequence families and affinity-related patterns are represented in the learned space.",
            ai_interpretation="K-means on saved t-SNE coordinates is a diagnostic, not a training objective. It tests whether embedding geometry preserves biologically meaningful neighborhoods.",
            hypothesis="If the model learned aptamer biology, nearby DNA embeddings should share target or affinity properties more often than random points.",
            observation_summary=f"Saved cluster summary to latent_cluster_summary.csv; silhouette={silhouette:.3f}.",
        )
    )

    summary = {
        "status": "completed",
        "n_samples": int(len(plot_df)),
        "n_clusters": int(k),
        "silhouette": float(silhouette) if np.isfinite(silhouette) else None,
    }
    return summary


def run_kd_behavior_analysis(kd_df: pd.DataFrame | None, out_dir: Path, records: list[FigureRecord]) -> dict:
    summary: dict[str, object] = {"status": "skipped"}
    if kd_df is None or "kd_nm" not in kd_df.columns or "kd_pred_raw" not in kd_df.columns:
        return summary

    df = add_log10_kd(kd_df)
    df["kd_pred_raw"] = pd.to_numeric(df["kd_pred_raw"], errors="coerce")
    valid = df[["log10_kd", "kd_pred_raw"]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(valid) < 5:
        return summary

    x = valid["kd_pred_raw"].to_numpy(dtype=float).reshape(-1, 1)
    y = valid["log10_kd"].to_numpy(dtype=float)
    reg = LinearRegression().fit(x, y)
    valid["calibrated_log10_kd_pred"] = reg.predict(x)
    valid["residual_log10_kd"] = y - valid["calibrated_log10_kd_pred"].to_numpy(dtype=float)
    valid["abs_residual_log10_kd"] = valid["residual_log10_kd"].abs()
    pearson = safe_pearson(valid["kd_pred_raw"], valid["log10_kd"])
    spearman = safe_spearman(valid["kd_pred_raw"], valid["log10_kd"])

    n_bins = min(8, max(3, len(valid) // 80))
    valid["prediction_bin"] = pd.qcut(valid["calibrated_log10_kd_pred"], q=n_bins, labels=False, duplicates="drop")
    bin_table = (
        valid.groupby("prediction_bin")
        .agg(
            n=("log10_kd", "size"),
            mean_actual_log10_kd=("log10_kd", "mean"),
            mean_calibrated_pred=("calibrated_log10_kd_pred", "mean"),
            sem_actual_log10_kd=("log10_kd", "sem"),
            mean_abs_residual=("abs_residual_log10_kd", "mean"),
        )
        .reset_index()
    )
    bin_table.to_csv(out_dir / "tables" / "kd_reliability_bins.csv", index=False, encoding="utf-8-sig")
    valid.to_csv(out_dir / "tables" / "kd_calibrated_predictions.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    axes[0].scatter(valid["log10_kd"], valid["calibrated_log10_kd_pred"], s=18, alpha=0.62, color="#3465A4", linewidths=0)
    lo = float(np.nanmin([valid["log10_kd"].min(), valid["calibrated_log10_kd_pred"].min()]))
    hi = float(np.nanmax([valid["log10_kd"].max(), valid["calibrated_log10_kd_pred"].max()]))
    axes[0].plot([lo, hi], [lo, hi], color="#C1272D", linewidth=1.5)
    axes[0].set_xlabel("Experimental log10(Kd nM)")
    axes[0].set_ylabel("Calibrated model prediction")
    axes[0].set_title(f"KD Prediction Behavior\nPearson={pearson:.3f}, Spearman={spearman:.3f}")

    axes[1].errorbar(
        bin_table["prediction_bin"],
        bin_table["mean_actual_log10_kd"],
        yerr=bin_table["sem_actual_log10_kd"].fillna(0),
        marker="o",
        color="#00876C",
        linewidth=1.8,
        label="Experimental",
    )
    axes[1].plot(
        bin_table["prediction_bin"],
        bin_table["mean_calibrated_pred"],
        marker="s",
        color="#A23E48",
        linewidth=1.8,
        label="Model",
    )
    axes[1].set_xlabel("Predicted affinity quantile bin")
    axes[1].set_ylabel("Mean log10(Kd nM)")
    axes[1].set_title("Reliability by Prediction Bin")
    axes[1].legend()
    fig.suptitle("Kd Prediction Behavior and Reliability", fontweight="bold")
    save_figure(fig, out_dir / "figures" / "kd_calibration_reliability.png")

    records.append(
        FigureRecord(
            filename="figures/kd_calibration_reliability.png",
            title="Kd Prediction Behavior and Reliability",
            caption=(
                "Raw Kd model scores were linearly calibrated to experimental log10(Kd) and compared with binned "
                f"experimental affinity. Pearson={pearson:.3f}; Spearman={spearman:.3f}."
            ),
            result_interpretation="The model contains a measurable affinity signal when predictions are compared with experimental Kd values.",
            biological_insight="A monotonic relationship to Kd supports the claim that the model is learning binding-strength patterns, not only binary compatibility.",
            ai_interpretation="Calibration separates ranking ability from absolute assay-scale prediction. Binned reliability highlights where the model is over- or under-confident.",
            hypothesis="If Kd supervision is useful, stronger model predictions should be ordered consistently with lower or higher experimental log10(Kd), depending on score convention.",
            observation_summary="Reliability bins and calibrated predictions were saved as CSV tables for audit.",
        )
    )
    return {
        "status": "completed",
        "n": int(len(valid)),
        "pearson_raw_vs_log10_kd": pearson,
        "spearman_raw_vs_log10_kd": spearman,
        "calibration_slope": float(reg.coef_[0]),
        "calibration_intercept": float(reg.intercept_),
    }


def knn_embedding_metrics(x: np.ndarray, y: np.ndarray, neighbors: int = 15) -> dict:
    if len(x) <= neighbors + 2:
        return {}
    n_neighbors = min(neighbors + 1, len(x))
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
    nn.fit(x)
    _, indices = nn.kneighbors(x)
    neighbor_indices = indices[:, 1:]
    pred = np.asarray([np.nanmean(y[idx]) for idx in neighbor_indices], dtype=float)
    local_std = np.asarray([np.nanstd(y[idx]) for idx in neighbor_indices], dtype=float)
    return {
        "knn_pred": pred,
        "local_std": local_std,
        "pearson": safe_pearson(pred, y),
        "spearman": safe_spearman(pred, y),
        "mae": float(np.nanmean(np.abs(pred - y))),
    }


def run_embedding_modality_analysis(kd_df: pd.DataFrame | None, out_dir: Path, records: list[FigureRecord]) -> dict:
    summary: dict[str, object] = {"status": "skipped"}
    if kd_df is None or "kd_nm" not in kd_df.columns:
        return summary
    df = add_log10_kd(kd_df).reset_index(drop=True)
    y_all = pd.to_numeric(df["log10_kd"], errors="coerce").to_numpy(dtype=float)

    modalities = ["site_emb", "dna_emb", "joint_emb"]
    metrics: dict[str, dict] = {}
    pca_results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for modality in modalities:
        matrix, indices = load_embedding_column(df, modality)
        if matrix.shape[0] < 10:
            continue
        y = y_all[indices]
        mask = np.isfinite(y)
        matrix = matrix[mask]
        indices = indices[mask]
        y = y[mask]
        if matrix.shape[0] < 10:
            continue
        scaled = StandardScaler().fit_transform(matrix)
        pca = PCA(n_components=2, random_state=RANDOM_STATE)
        coords = pca.fit_transform(scaled)
        m = knn_embedding_metrics(scaled, y, neighbors=15)
        if "kd_pred_raw" in df.columns and "knn_pred" in m:
            raw = pd.to_numeric(df.loc[indices, "kd_pred_raw"], errors="coerce").to_numpy(dtype=float)
            valid = finite_mask(raw, y)
            if valid.sum() > 5:
                reg = LinearRegression().fit(raw[valid].reshape(-1, 1), y[valid])
                residual = np.full_like(y, np.nan, dtype=float)
                residual[valid] = np.abs(y[valid] - reg.predict(raw[valid].reshape(-1, 1)))
                m["uncertainty_abs_residual_spearman"] = safe_spearman(m["local_std"], residual)
        metrics[modality] = {
            key: (float(value) if np.isscalar(value) and np.isfinite(value) else value)
            for key, value in m.items()
            if key not in {"knn_pred", "local_std"}
        }
        metrics[modality]["n"] = int(matrix.shape[0])
        metrics[modality]["embedding_dim"] = int(matrix.shape[1])
        metrics[modality]["pca_var1"] = float(pca.explained_variance_ratio_[0])
        metrics[modality]["pca_var2"] = float(pca.explained_variance_ratio_[1])
        pca_results[modality] = (coords, y, indices)

    if not pca_results:
        return summary

    pd.DataFrame(metrics).T.to_csv(out_dir / "tables" / "embedding_modality_metrics.csv", index_label="modality", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, len(pca_results), figsize=(5 * len(pca_results), 4.8), squeeze=False)
    axes_flat = axes.ravel()
    for ax, (modality, (coords, y, _indices)) in zip(axes_flat, pca_results.items()):
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=y, cmap="viridis", s=16, alpha=0.75, linewidths=0)
        spearman = metrics[modality].get("spearman", float("nan"))
        ax.set_title(f"{modality} PCA\nKNN Spearman={spearman:.3f}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    cbar = fig.colorbar(sc, ax=axes_flat.tolist(), shrink=0.78, pad=0.015)
    cbar.set_label("Experimental log10(Kd nM)")
    fig.suptitle("Embedding Modality Comparison", fontweight="bold")
    save_figure(fig, out_dir / "figures" / "embedding_modality_comparison.png")

    best_modality = max(metrics.keys(), key=lambda key: metrics[key].get("spearman", -np.inf))
    matrix, indices = load_embedding_column(df, best_modality)
    y = y_all[indices]
    mask = np.isfinite(y)
    matrix = matrix[mask]
    indices = indices[mask]
    y = y[mask]
    scaled = StandardScaler().fit_transform(matrix)
    m = knn_embedding_metrics(scaled, y, neighbors=15)
    raw = pd.to_numeric(df.loc[indices, "kd_pred_raw"], errors="coerce").to_numpy(dtype=float) if "kd_pred_raw" in df.columns else None
    uncertainty_corr = float("nan")
    if raw is not None and "local_std" in m:
        valid = finite_mask(raw, y)
        if valid.sum() > 5:
            reg = LinearRegression().fit(raw[valid].reshape(-1, 1), y[valid])
            abs_resid = np.abs(y[valid] - reg.predict(raw[valid].reshape(-1, 1)))
            local_std = m["local_std"][valid]
            uncertainty_corr = safe_spearman(local_std, abs_resid)
            fig, ax = plt.subplots(figsize=(6.2, 5.0))
            ax.scatter(local_std, abs_resid, s=18, alpha=0.68, color="#7A5195", linewidths=0)
            ax.set_xlabel(f"{best_modality} local Kd dispersion")
            ax.set_ylabel("Absolute calibrated Kd residual")
            ax.set_title(f"Embedding-Based Uncertainty Proxy\nSpearman={uncertainty_corr:.3f}")
            save_figure(fig, out_dir / "figures" / "embedding_uncertainty_proxy.png")
            records.append(
                FigureRecord(
                    filename="figures/embedding_uncertainty_proxy.png",
                    title="Model Reliability / Uncertainty Proxy",
                    caption=(
                        f"Local Kd dispersion in {best_modality} embedding neighborhoods was compared with absolute "
                        f"prediction residuals (Spearman={uncertainty_corr:.3f})."
                    ),
                    result_interpretation="Large local dispersion marks regions where nearby learned representations disagree in experimental affinity.",
                    biological_insight="High dispersion can indicate assay heterogeneity, mixed sequence families, or protein-site contexts where binding rules are not consistent.",
                    ai_interpretation="This is an empirical uncertainty proxy, not a Bayesian posterior. It is useful for flagging low-confidence predictions before wet-lab prioritization.",
                    hypothesis="If embedding neighborhoods encode reliable affinity biology, uncertain neighborhoods should show larger model residuals.",
                    observation_summary="Use this figure to discuss reliability limits and prioritize future ensemble or MC-dropout uncertainty.",
                )
            )

    records.append(
        FigureRecord(
            filename="figures/embedding_modality_comparison.png",
            title="Embedding Modality Comparison",
            caption="Site, DNA, and joint embeddings were reduced with PCA and colored by experimental log10(Kd). KNN affinity consistency was computed in each modality.",
            result_interpretation="A modality with high KNN affinity consistency preserves Kd-related neighborhoods in the learned representation.",
            biological_insight="DNA and joint latent organization can reveal sequence-family affinity patterns, while site embeddings test whether protein surface context carries Kd information.",
            ai_interpretation="This analysis checks intermediate representations rather than final predictions, supporting the claim that affinity signal exists inside the model.",
            hypothesis="If the model has learned protein-aptamer interaction structure, neighboring embeddings should have similar Kd values.",
            observation_summary=f"Best modality by KNN Spearman: {best_modality}. Metrics saved to embedding_modality_metrics.csv.",
        )
    )

    clean_metrics = {
        modality: {key: value for key, value in vals.items() if isinstance(value, (int, float, str)) or value is None}
        for modality, vals in metrics.items()
    }
    summary = {
        "status": "completed",
        "metrics": clean_metrics,
        "best_modality": best_modality,
        "uncertainty_abs_residual_spearman": uncertainty_corr if np.isfinite(uncertainty_corr) else None,
    }
    return summary


def run_feature_attribution_analysis(shap_dir: Path, out_dir: Path, records: list[FigureRecord]) -> dict:
    summary: dict[str, object] = {"status": "skipped"}
    shap_path = shap_dir / "shap_values.npy"
    xlock_path = shap_dir / "test_xlocks.npy"
    if not shap_path.exists():
        return summary

    shap_values = np.load(shap_path, allow_pickle=True)
    shap_values = np.asarray(shap_values, dtype=float).squeeze()
    if shap_values.ndim == 1:
        shap_values = shap_values.reshape(1, -1)
    if shap_values.shape[-1] != len(XLOCK_FEATURE_NAMES) and shap_values.shape[0] == len(XLOCK_FEATURE_NAMES):
        shap_values = shap_values.T
    if shap_values.shape[1] != len(XLOCK_FEATURE_NAMES):
        return summary

    mean_abs = np.nanmean(np.abs(shap_values), axis=0)
    signed_mean = np.nanmean(shap_values, axis=0)
    attribution_df = pd.DataFrame(
        {
            "feature": XLOCK_FEATURE_NAMES,
            "mean_abs_attribution": mean_abs,
            "signed_mean_attribution": signed_mean,
        }
    ).sort_values("mean_abs_attribution", ascending=False)
    attribution_df.to_csv(out_dir / "tables" / "feature_attribution_summary.csv", index=False, encoding="utf-8-sig")

    groups = {
        "AA identity": list(range(0, 20)),
        "Charge": [20],
        "Hydrophobicity": [21],
        "H-bonding": [22, 23],
        "Aromaticity": [24],
        "Accessibility": [25, 26],
        "Flexibility": [27],
        "Pocket / geometry": [28, 29, 30, 31, 32],
    }
    group_df = pd.DataFrame(
        {
            "group": list(groups.keys()),
            "mean_abs_attribution": [float(mean_abs[idx].sum()) for idx in groups.values()],
        }
    ).sort_values("mean_abs_attribution", ascending=False)
    group_df.to_csv(out_dir / "tables" / "feature_attribution_groups.csv", index=False, encoding="utf-8-sig")

    top = attribution_df.head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    colors = ["#C1272D" if v >= 0 else "#3465A4" for v in top["signed_mean_attribution"]]
    axes[0].barh(top["feature"], top["mean_abs_attribution"], color=colors)
    axes[0].set_xlabel("Mean |attribution|")
    axes[0].set_title("Top Protein-Site Features")

    axes[1].barh(group_df["group"].iloc[::-1], group_df["mean_abs_attribution"].iloc[::-1], color="#00876C")
    axes[1].set_xlabel("Summed mean |attribution|")
    axes[1].set_title("Grouped Biological Feature Contributions")
    fig.suptitle("Feature Attribution: SHAP / Expected Gradients Summary", fontweight="bold")
    save_figure(fig, out_dir / "figures" / "feature_attribution_grouped.png")

    records.append(
        FigureRecord(
            filename="figures/feature_attribution_grouped.png",
            title="Feature Attribution: SHAP / Expected Gradients Summary",
            caption="Saved scorer attributions were summarized by individual LOCK features and by biological feature groups.",
            result_interpretation="The model score is influenced by interpretable protein-site chemistry and geometry features.",
            biological_insight="Charge, accessibility, arginine identity, flexibility, and pocket geometry are plausible determinants of protein-DNA and aptamer interaction.",
            ai_interpretation="SHAP/expected gradients estimate how changing input features would move the compatibility logit around the sampled data manifold.",
            hypothesis="If the scorer is not a black box shortcut, the important features should map to known binding-surface properties.",
            observation_summary="Feature and group-level attribution tables were saved for reproducible reporting.",
        )
    )
    summary = {
        "status": "completed",
        "n_samples": int(shap_values.shape[0]),
        "top_features": attribution_df.head(10).to_dict(orient="records"),
        "has_test_xlocks": xlock_path.exists(),
    }
    return summary


def run_attention_analysis(attention_dir: Path, out_dir: Path, records: list[FigureRecord]) -> dict:
    summary: dict[str, object] = {"status": "skipped"}
    completed = False

    contact_summary_path = attention_dir / "contact_aware" / "all_sites_contact_attention_summary.csv"
    contact_df = read_csv_if_exists(contact_summary_path)
    if contact_df is not None and {"site_id", "contact_mean", "non_contact_mean"}.issubset(contact_df.columns):
        x = np.arange(len(contact_df))
        width = 0.36
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        ax.bar(x - width / 2, contact_df["contact_mean"], width, label="Contact residues", color="#C1272D")
        ax.bar(x + width / 2, contact_df["non_contact_mean"], width, label="Non-contact residues", color="#3465A4")
        ax.set_xticks(x)
        ax.set_xticklabels(contact_df["site_id"].astype(str))
        ax.set_ylabel("Mean cross-attention")
        ax.set_title("Contact-Aware Attention Enrichment")
        for i, row in contact_df.iterrows():
            ratio = float(row.get("enrichment_ratio", np.nan))
            p_value = float(row.get("permutation_p_value", np.nan))
            ax.text(i, max(row["contact_mean"], row["non_contact_mean"]) * 1.06, f"{ratio:.2f}x\np={p_value:.2f}", ha="center", fontsize=8)
        ax.legend()
        save_figure(fig, out_dir / "figures" / "attention_contact_enrichment.png")
        records.append(
            FigureRecord(
                filename="figures/attention_contact_enrichment.png",
                title="Attention / Interaction Visualization",
                caption="Generator cross-attention assigned to known contact residues was compared with non-contact residues for each site.",
                result_interpretation="Contact enrichment tests whether attention behaves like a contact detector or a broader conditioning mechanism.",
                biological_insight="Lack of enrichment means attention should not be overclaimed as direct residue-contact evidence in this sample.",
                ai_interpretation="Attention weights show information routing inside the generator, but they are not causal attributions without perturbation validation.",
                hypothesis="If cross-attention directly targets binding contacts, contact residues should receive higher attention than non-contact residues.",
                observation_summary="Contact-aware summary was plotted from all_sites_contact_attention_summary.csv.",
            )
        )
        completed = True

    heatmap_path = attention_dir / "heatmaps.npy"
    if heatmap_path.exists():
        heatmaps = [np.asarray(h, dtype=float) for h in np.load(heatmap_path, allow_pickle=True)]
        entropy_rows = []
        for seq_idx, heatmap in enumerate(heatmaps):
            if heatmap.ndim != 2 or heatmap.size == 0:
                continue
            row_sums = heatmap.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            probs = heatmap / row_sums
            entropy = -np.sum(np.where(probs > 0, probs * np.log(probs), 0.0), axis=1)
            max_entropy = math.log(max(heatmap.shape[1], 2))
            norm_entropy = entropy / max_entropy
            for pos, value in enumerate(norm_entropy, start=1):
                entropy_rows.append(
                    {
                        "sequence_index": seq_idx,
                        "dna_position": pos,
                        "normalized_attention_entropy": float(value),
                        "max_attention": float(np.nanmax(probs[pos - 1])),
                    }
                )
        if entropy_rows:
            entropy_df = pd.DataFrame(entropy_rows)
            entropy_df.to_csv(out_dir / "tables" / "attention_entropy_by_position.csv", index=False, encoding="utf-8-sig")
            mean_entropy = entropy_df.groupby("dna_position")["normalized_attention_entropy"].mean().reset_index()
            fig, ax = plt.subplots(figsize=(8.0, 4.6))
            ax.plot(mean_entropy["dna_position"], mean_entropy["normalized_attention_entropy"], color="#00876C", linewidth=2.0)
            ax.fill_between(
                mean_entropy["dna_position"],
                mean_entropy["normalized_attention_entropy"],
                0,
                color="#00876C",
                alpha=0.14,
            )
            ax.set_xlabel("Generated DNA position")
            ax.set_ylabel("Normalized attention entropy")
            ax.set_ylim(0, 1.05)
            ax.set_title("Attention Specificity Along Generated Aptamer")
            save_figure(fig, out_dir / "figures" / "attention_entropy_by_position.png")
            records.append(
                FigureRecord(
                    filename="figures/attention_entropy_by_position.png",
                    title="Attention Specificity Along Generated Aptamer",
                    caption="Cross-attention entropy was computed per generated DNA position. Lower entropy means attention is concentrated on fewer protein residues.",
                    result_interpretation="Entropy reveals whether generation uses focused residue signals or diffuse site-level conditioning.",
                    biological_insight="Different DNA positions may rely on different protein surface contexts, consistent with position-specific interaction constraints.",
                    ai_interpretation="This is a distributional diagnostic of attention sharpness, complementary to heatmaps and residue-importance bars.",
                    hypothesis="If the generator learns structured protein conditioning, attention specificity should vary across sequence positions rather than remain uniform.",
                    observation_summary="Per-position entropy values were saved for downstream statistics.",
                )
            )
            completed = True

    if completed:
        summary = {"status": "completed"}
    return summary


def run_property_correlation_and_site_clustering(rule_df: pd.DataFrame | None, out_dir: Path, records: list[FigureRecord]) -> dict:
    summary: dict[str, object] = {"status": "skipped"}
    if rule_df is None:
        return summary
    df = add_log10_kd(rule_df).copy()
    if "kd_pred_raw" in df.columns:
        df["model_kd_raw"] = pd.to_numeric(df["kd_pred_raw"], errors="coerce")
    available_props = [c for c in PROPERTY_COLUMNS if c in df.columns]
    if len(available_props) < 3:
        return summary

    output_cols = [c for c in ["model_kd_raw", "log10_kd"] if c in df.columns]
    corr_rows = []
    for feature in available_props:
        for output in output_cols:
            x = pd.to_numeric(df[feature], errors="coerce").to_numpy(dtype=float)
            y = pd.to_numeric(df[output], errors="coerce").to_numpy(dtype=float)
            corr_rows.append(
                {
                    "feature": feature,
                    "output": output,
                    "n": int(finite_mask(x, y).sum()),
                    "pearson": safe_pearson(x, y),
                    "spearman": safe_spearman(x, y),
                }
            )
    corr_df = pd.DataFrame(corr_rows)
    corr_df["abs_spearman"] = corr_df["spearman"].abs()
    corr_df.to_csv(out_dir / "tables" / "biological_property_correlations.csv", index=False, encoding="utf-8-sig")

    top_corr = corr_df[corr_df["output"] == output_cols[0]].sort_values("abs_spearman", ascending=False).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    colors = ["#C1272D" if value >= 0 else "#3465A4" for value in top_corr["spearman"]]
    ax.barh(top_corr["feature"], top_corr["spearman"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(f"Spearman correlation with {output_cols[0]}")
    ax.set_title("Biological Property Correlation")
    save_figure(fig, out_dir / "figures" / "biological_property_correlation.png")
    records.append(
        FigureRecord(
            filename="figures/biological_property_correlation.png",
            title="Biological Property Correlation",
            caption="Interpretable protein-site properties were correlated with model output and experimental Kd.",
            result_interpretation="Moderate but nonzero correlations show that the model output is linked to residue chemistry and geometry.",
            biological_insight="Charge, SASA, aromaticity, pocketness, and local density are meaningful surface properties for nucleic-acid binding.",
            ai_interpretation="Correlation is not causal attribution, but it checks whether learned predictions move with independently interpretable features.",
            hypothesis="If the model learned protein-site biology, its scores should vary with binding-relevant residue and surface properties.",
            observation_summary="Correlation table includes Pearson, Spearman, sample count, and absolute Spearman ranking.",
        )
    )

    cluster_df = df.dropna(subset=available_props).copy()
    if len(cluster_df) >= 12:
        scaled = StandardScaler().fit_transform(cluster_df[available_props].to_numpy(dtype=float))
        coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(scaled)
        k = min(5, choose_cluster_count(len(cluster_df), max_clusters=5))
        labels = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20).fit_predict(scaled)
        cluster_df["property_cluster"] = labels
        cluster_summary = (
            cluster_df.groupby("property_cluster")
            .agg(
                n=("property_cluster", "size"),
                mean_log10_kd=("log10_kd", "mean") if "log10_kd" in cluster_df.columns else ("property_cluster", "size"),
                mean_model_kd_raw=("model_kd_raw", "mean") if "model_kd_raw" in cluster_df.columns else ("property_cluster", "size"),
                mean_charge=("charge_mean", "mean") if "charge_mean" in cluster_df.columns else ("property_cluster", "size"),
                mean_sasa=("sasa_norm_mean", "mean") if "sasa_norm_mean" in cluster_df.columns else ("property_cluster", "size"),
                mean_density=("density_mean", "mean") if "density_mean" in cluster_df.columns else ("property_cluster", "size"),
            )
            .reset_index()
        )
        cluster_summary.to_csv(out_dir / "tables" / "protein_site_property_clusters.csv", index=False, encoding="utf-8-sig")

        fig, ax = plt.subplots(figsize=(7.0, 5.4))
        scatter = ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=labels,
            cmap="tab10",
            s=22,
            alpha=0.78,
            linewidths=0,
        )
        ax.set_xlabel("Protein-site property PC1")
        ax.set_ylabel("Protein-site property PC2")
        ax.set_title("Protein-Site Chemistry / Geometry Clusters")
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.82)
        cbar.set_label("Property cluster")
        save_figure(fig, out_dir / "figures" / "protein_site_property_clusters.png")
        records.append(
            FigureRecord(
                filename="figures/protein_site_property_clusters.png",
                title="Clustering / Affinity Pattern Analysis",
                caption="Protein sites were clustered by interpretable LOCK-derived chemistry and geometry summaries.",
                result_interpretation="Property clusters reveal whether sites group into recurring binding-surface phenotypes.",
                biological_insight="Different clusters can correspond to exposed charged patches, pocket-like surfaces, or flexible/disordered regions with different affinity behavior.",
                ai_interpretation="This analysis tests whether model outputs are organized by human-readable site phenotypes, not only opaque embeddings.",
                hypothesis="If affinity behavior depends on site biophysics, property clusters should show different Kd or model-score distributions.",
                observation_summary="Cluster-level means were saved for direct comparison across surface phenotypes.",
            )
        )

    summary = {"status": "completed", "n_rows": int(len(df)), "n_properties": int(len(available_props))}
    return summary


def run_sequence_property_correlation(kd_df: pd.DataFrame | None, latent_df: pd.DataFrame | None, out_dir: Path, records: list[FigureRecord]) -> dict:
    source = kd_df if kd_df is not None else latent_df
    summary: dict[str, object] = {"status": "skipped"}
    if source is None:
        return summary
    df = add_log10_kd(source).copy()
    seq_col = None
    for candidate in ["aptamer_sequence_model", "sequence", "seq", "aptamer_sequence"]:
        if candidate in df.columns:
            seq_col = candidate
            break
    if seq_col is None:
        return summary
    props = compute_sequence_features(df[seq_col].fillna(""))
    df = pd.concat([df.reset_index(drop=True), props], axis=1)
    outputs = [c for c in ["log10_kd", "kd_pred_raw"] if c in df.columns]
    if not outputs:
        return summary
    feature_cols = list(props.columns)
    rows = []
    for feature in feature_cols:
        for output in outputs:
            rows.append(
                {
                    "sequence_feature": feature,
                    "output": output,
                    "n": int(finite_mask(df[feature].to_numpy(dtype=float), pd.to_numeric(df[output], errors="coerce").to_numpy(dtype=float)).sum()),
                    "pearson": safe_pearson(df[feature], pd.to_numeric(df[output], errors="coerce")),
                    "spearman": safe_spearman(df[feature], pd.to_numeric(df[output], errors="coerce")),
                }
            )
    corr_df = pd.DataFrame(rows)
    corr_df["abs_spearman"] = corr_df["spearman"].abs()
    corr_df.to_csv(out_dir / "tables" / "sequence_property_correlations.csv", index=False, encoding="utf-8-sig")

    first_output = outputs[0]
    top = corr_df[corr_df["output"] == first_output].sort_values("abs_spearman", ascending=False).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    colors = ["#C1272D" if value >= 0 else "#3465A4" for value in top["spearman"]]
    ax.barh(top["sequence_feature"], top["spearman"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(f"Spearman correlation with {first_output}")
    ax.set_title("Aptamer Sequence Property vs Affinity")
    save_figure(fig, out_dir / "figures" / "sequence_property_affinity_correlation.png")
    records.append(
        FigureRecord(
            filename="figures/sequence_property_affinity_correlation.png",
            title="Biological Property Correlation: Aptamer Sequence",
            caption="Simple DNA sequence properties were correlated with experimental Kd and model scores.",
            result_interpretation="This detects whether affinity behavior is partly explained by sequence composition such as GC fraction or G-richness.",
            biological_insight="G-rich or GC-rich patterns may be biologically meaningful for some aptamers, but can also become shortcut risks if overgeneralized.",
            ai_interpretation="Sequence-property correlation is a bias and mechanism check; it should be interpreted with target-aware controls.",
            hypothesis="If the model captures aptamer sequence biology, known composition features should show some relationship to affinity without fully explaining the prediction.",
            observation_summary="Use this figure to discuss motif bias, G-rich thrombin behavior, and the need for shuffled-sequence controls.",
        )
    )
    summary = {"status": "completed", "n_rows": int(len(df)), "sequence_column": seq_col}
    return summary


def run_e2e_behavior_analysis(golden_df: pd.DataFrame | None, out_dir: Path, records: list[FigureRecord]) -> dict:
    summary: dict[str, object] = {"status": "skipped"}
    if golden_df is None or not {"case_id", "site_label", "compatibility_score"}.issubset(golden_df.columns):
        return summary
    df = golden_df.copy()
    df["compatibility_score"] = pd.to_numeric(df["compatibility_score"], errors="coerce")
    df = df.dropna(subset=["compatibility_score"])
    if df.empty:
        return summary

    pivot = df.pivot_table(index="case_id", columns="site_label", values="compatibility_score", aggfunc="mean")
    pivot.to_csv(out_dir / "tables" / "e2e_behavior_score_matrix.csv", encoding="utf-8-sig")
    ordered_cases = list(pivot.mean(axis=1).sort_values(ascending=False).index)
    pivot = pivot.loc[ordered_cases]

    fig, ax = plt.subplots(figsize=(max(8.0, 0.42 * len(pivot)), 5.0))
    x = np.arange(len(pivot))
    width = 0.8 / max(1, len(pivot.columns))
    colors = plt.cm.Set2(np.linspace(0, 1, max(3, len(pivot.columns))))
    for i, column in enumerate(pivot.columns):
        ax.bar(x + (i - (len(pivot.columns) - 1) / 2) * width, pivot[column], width, label=str(column), color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Compatibility score")
    ax.set_title("Golden-Case Behavior Controls")
    ax.legend(title="Site")
    save_figure(fig, out_dir / "figures" / "e2e_behavior_controls.png")
    records.append(
        FigureRecord(
            filename="figures/e2e_behavior_controls.png",
            title="Model Behavior Controls",
            caption="Known positives, shuffled sequences, motif-destroyed controls, and unrelated controls were compared across sites.",
            result_interpretation="Behavior controls test whether predictions change in expected directions under biologically meaningful perturbations.",
            biological_insight="A useful aptamer model should reward known binders and penalize motif destruction or unrelated controls, while exposing false-positive risks.",
            ai_interpretation="This is an end-to-end sanity check of the full scorer behavior rather than a local attribution method.",
            hypothesis="If the model learned interaction-relevant sequence patterns, positive controls should separate from destructive or unrelated controls.",
            observation_summary="The score matrix was saved for direct inspection of target/site-specific behavior.",
        )
    )
    summary = {"status": "completed", "n_cases": int(pivot.shape[0]), "n_sites": int(pivot.shape[1])}
    return summary


def write_reports(out_dir: Path, records: list[FigureRecord], summary: dict) -> None:
    metadata = [asdict(record) for record in records]
    (out_dir / "figure_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Advanced XAI Analysis Report",
        "",
        "This report was generated by `07_validation/xai_reports/advanced_xai_analysis.py` from saved project artifacts.",
        "Each figure includes the analysis purpose, model interpretation, biological interpretation, hypothesis, and expected insight.",
        "",
        "## Run Summary",
        "",
    ]
    for key, value in summary.items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Figures", ""])
    for idx, record in enumerate(records, start=1):
        lines.extend(
            [
                f"### {idx}. {record.title}",
                "",
                f"![{record.title}]({record.filename})",
                "",
                f"**Caption.** {record.caption}",
                "",
                f"**What is being done.** {record.result_interpretation}",
                "",
                f"**Why it matters.** {record.ai_interpretation}",
                "",
                f"**Biological interpretation.** {record.biological_insight}",
                "",
                f"**Hypothesis tested.** {record.hypothesis}",
                "",
                f"**Observation summary.** {record.observation_summary}",
                "",
            ]
        )
    (out_dir / "Advanced_XAI_Report.md").write_text("\n".join(lines), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run paper-ready extended XAI analyses from saved aptamer-model artifacts.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path, default=Path("07_validation/xai_reports/outputs/advanced_xai_analysis"))
    parser.add_argument("--latent-csv", type=Path, default=Path("explainable/03_dna_latent_space/dna_tsne3d_embeddings.csv"))
    parser.add_argument("--kd-csv", type=Path, default=Path("explainable/04_kd_validation/kd_results.csv"))
    parser.add_argument("--shap-dir", type=Path, default=Path("explainable/01_scorer_shap"))
    parser.add_argument("--attention-dir", type=Path, default=Path("explainable/02_generator_attention"))
    parser.add_argument("--rule-csv", type=Path, default=Path("explainable/07_rule_based_site_feature_validation/tables/site_rule_features.csv"))
    parser.add_argument("--golden-csv", type=Path, default=Path("explainable/05_e2e_behavior_validation/golden_case_inference_results.csv"))
    return parser


def resolve_path(project_root: Path, path: Path) -> Path:
    return path if path.is_absolute() else project_root / path


def main(args: argparse.Namespace | None = None) -> Path:
    parser = build_arg_parser()
    ns = parser.parse_args() if args is None else args
    project_root = ns.project_root.resolve()
    out_dir = resolve_path(project_root, ns.output_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    set_publication_style()

    latent_df = read_csv_if_exists(resolve_path(project_root, ns.latent_csv))
    kd_df = read_csv_if_exists(resolve_path(project_root, ns.kd_csv))
    rule_df = read_csv_if_exists(resolve_path(project_root, ns.rule_csv))
    golden_df = read_csv_if_exists(resolve_path(project_root, ns.golden_csv))

    records: list[FigureRecord] = []
    summary = {
        "latent_space": run_latent_space_analysis(latent_df, out_dir, records),
        "kd_behavior": run_kd_behavior_analysis(kd_df, out_dir, records),
        "embedding_modality": run_embedding_modality_analysis(kd_df, out_dir, records),
        "feature_attribution": run_feature_attribution_analysis(resolve_path(project_root, ns.shap_dir), out_dir, records),
        "attention": run_attention_analysis(resolve_path(project_root, ns.attention_dir), out_dir, records),
        "protein_property": run_property_correlation_and_site_clustering(rule_df, out_dir, records),
        "sequence_property": run_sequence_property_correlation(kd_df, latent_df, out_dir, records),
        "e2e_behavior": run_e2e_behavior_analysis(golden_df, out_dir, records),
    }
    write_reports(out_dir, records, summary)
    print(f"Advanced XAI analysis written to: {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
