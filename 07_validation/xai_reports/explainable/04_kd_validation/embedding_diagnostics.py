from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, silhouette_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
TASK_DIR = Path(__file__).resolve().parent
SOURCE = TASK_DIR / "kd_results.csv"
OUT_DIR = TASK_DIR / "embedding_diagnostics"


def parse_vector(value: object) -> np.ndarray:
    text = str(value).strip()
    text = text.replace("\n", " ").replace("[", " ").replace("]", " ")
    vec = np.fromstring(text, sep=" ", dtype=np.float32)
    if vec.size == 0:
        raise ValueError("empty embedding vector")
    return vec


def load_embeddings() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    cols = [
        "sample_id",
        "target_name",
        "kd_nm",
        "kd_pred_raw",
        "site_emb",
        "dna_emb",
        "joint_emb",
    ]
    df = pd.read_csv(SOURCE, usecols=cols)
    df["kd_nm"] = pd.to_numeric(df["kd_nm"], errors="coerce")
    df["kd_pred_raw"] = pd.to_numeric(df["kd_pred_raw"], errors="coerce")
    df = df[df["kd_nm"].notna() & df["kd_pred_raw"].notna()].copy()
    df["log10_kd"] = np.log10(np.clip(df["kd_nm"].astype(float), 1e-9, None))

    embeddings: dict[str, np.ndarray] = {}
    keep = np.ones(len(df), dtype=bool)
    for name in ["site_emb", "dna_emb", "joint_emb"]:
        parsed = []
        for idx, value in enumerate(df[name].values):
            try:
                parsed.append(parse_vector(value))
            except ValueError:
                keep[idx] = False
                parsed.append(None)
        if not keep.all():
            break

    if not keep.all():
        df = df.iloc[np.where(keep)[0]].copy()

    for name in ["site_emb", "dna_emb", "joint_emb"]:
        embeddings[name] = np.stack([parse_vector(value) for value in df[name].values])

    return df.reset_index(drop=True), embeddings


def pca_2d(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scaled = StandardScaler().fit_transform(x)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(scaled)
    return coords, pca.explained_variance_ratio_


def knn_cv_metrics(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    n_neighbors = min(15, max(3, len(y) // 30))
    model = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=n_neighbors, weights="distance"))
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    pred = cross_val_predict(model, x, y, cv=cv)
    pearson = pearsonr(y, pred).statistic
    spearman = spearmanr(y, pred).statistic
    mae = mean_absolute_error(y, pred)
    return pred, {
        "knn_neighbors": int(n_neighbors),
        "knn_pearson": float(pearson),
        "knn_spearman": float(spearman),
        "knn_mae_log10_kd": float(mae),
    }


def target_silhouette(x: np.ndarray, targets: pd.Series) -> float | None:
    counts = targets.value_counts()
    eligible = targets.isin(counts[counts >= 10].index)
    if eligible.sum() < 20 or targets[eligible].nunique() < 2:
        return None
    x_sub = StandardScaler().fit_transform(x[eligible.values])
    labels = targets[eligible].astype("category").cat.codes.values
    return float(silhouette_score(x_sub, labels, metric="euclidean"))


def plot_pca(df: pd.DataFrame, pca_data: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for ax, (name, (coords, var)) in zip(axes, pca_data.items()):
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=df["log10_kd"], cmap="turbo", s=18, alpha=0.82)
        ax.set_title(f"{name.replace('_', ' ').title()} PCA")
        ax.set_xlabel(f"PC1 ({var[0] * 100:.1f}%)")
        ax.set_ylabel(f"PC2 ({var[1] * 100:.1f}%)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    cbar = fig.colorbar(sc, ax=axes, shrink=0.75, pad=0.01)
    cbar.set_label("Actual log10(KD / nM)")
    fig.suptitle("Intermediate Embeddings Colored by Experimental KD", fontweight="bold")
    fig.savefig(OUT_DIR / "embedding_modality_pca_kd.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_knn(df: pd.DataFrame, predictions: dict[str, np.ndarray], metrics: dict[str, dict[str, float]]) -> None:
    y = df["log10_kd"].values
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    lo = min(y.min(), *(pred.min() for pred in predictions.values()))
    hi = max(y.max(), *(pred.max() for pred in predictions.values()))
    for ax, (name, pred) in zip(axes, predictions.items()):
        ax.scatter(y, pred, c="#2E86AB", s=18, alpha=0.75, edgecolors="none")
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0, alpha=0.65)
        m = metrics[name]
        ax.set_title(
            f"{name.replace('_', ' ').title()}\n"
            f"Pearson={m['knn_pearson']:.3f}, Spearman={m['knn_spearman']:.3f}"
        )
        ax.set_xlabel("Actual log10(KD / nM)")
        ax.set_ylabel("KNN-estimated log10(KD / nM)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Local KD Consistency in Embedding Space", fontweight="bold")
    fig.savefig(OUT_DIR / "embedding_knn_kd_consistency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_summary(metrics: dict[str, dict[str, float]]) -> None:
    rows = []
    for name, metric in metrics.items():
        rows.append({"embedding": name, "metric": "Pearson", "value": metric["knn_pearson"]})
        rows.append({"embedding": name, "metric": "Spearman", "value": metric["knn_spearman"]})
    data = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(3)
    width = 0.34
    names = ["site_emb", "dna_emb", "joint_emb"]
    for offset, metric in [(-width / 2, "Pearson"), (width / 2, "Spearman")]:
        vals = [data[(data["embedding"] == n) & (data["metric"] == metric)]["value"].iloc[0] for n in names]
        bars = ax.bar(x + offset, vals, width=width, label=metric)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(["Site", "DNA", "Joint"])
    ax.set_ylim(0, max(0.1, data["value"].max() + 0.12))
    ax.set_ylabel("5-fold KNN correlation with log10(KD)")
    ax.set_title("Which Embedding Carries KD Signal?", fontweight="bold")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(OUT_DIR / "embedding_signal_summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(df: pd.DataFrame, metrics: dict[str, dict[str, float]], pca_var: dict[str, list[float]]) -> None:
    best = max(metrics.items(), key=lambda item: item[1]["knn_spearman"])[0]
    lines = [
        "# Embedding Diagnostics Report",
        "",
        "## Summary",
        f"- Samples analyzed: {len(df)}",
        f"- Targets represented: {df['target_name'].nunique()}",
        f"- Best KD-locality embedding by Spearman: `{best}`",
        "",
        "## Metrics",
        "| Embedding | KNN Pearson | KNN Spearman | MAE log10(KD) | Target silhouette | PCA variance PC1+PC2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, metric in metrics.items():
        sil = metric.get("target_silhouette")
        sil_text = "NA" if sil is None else f"{sil:.3f}"
        lines.append(
            f"| {name} | {metric['knn_pearson']:.3f} | {metric['knn_spearman']:.3f} | "
            f"{metric['knn_mae_log10_kd']:.3f} | {sil_text} | {sum(pca_var[name]):.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "The KNN test asks whether nearby points in each embedding space have similar experimental KD.",
            "A stronger score means that the representation preserves affinity-relevant local structure.",
            "This is a model-diagnostic test, not a wet-lab validation.",
            "",
            "## Generated Figures",
            "- `embedding_modality_pca_kd.png`",
            "- `embedding_knn_kd_consistency.png`",
            "- `embedding_signal_summary.png`",
        ]
    )
    (OUT_DIR / "embedding_diagnostics_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    df, embeddings = load_embeddings()
    y = df["log10_kd"].values

    pca_data = {}
    pca_var = {}
    predictions = {}
    metrics = {}
    for name, x in embeddings.items():
        coords, var = pca_2d(x)
        pca_data[name] = (coords, var)
        pca_var[name] = [float(var[0]), float(var[1])]
        pred, metric = knn_cv_metrics(x, y)
        metric["target_silhouette"] = target_silhouette(x, df["target_name"])
        predictions[name] = pred
        metrics[name] = metric

    plot_pca(df, pca_data)
    plot_knn(df, predictions, metrics)
    plot_summary(metrics)

    pd.DataFrame(
        [{"embedding": name, **metric, "pca_pc1": pca_var[name][0], "pca_pc2": pca_var[name][1]} for name, metric in metrics.items()]
    ).to_csv(OUT_DIR / "embedding_diagnostics_metrics.csv", index=False)
    (OUT_DIR / "embedding_diagnostics_metrics.json").write_text(
        json.dumps({"metrics": metrics, "pca_variance": pca_var}, indent=2),
        encoding="utf-8",
    )
    write_report(df, metrics, pca_var)
    print(f"Saved embedding diagnostics to {OUT_DIR}")


if __name__ == "__main__":
    main()
