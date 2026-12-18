from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

PANELS = [
    (
        "A",
        "Scorer SHAP",
        ROOT / "explainable" / "01_scorer_shap" / "shap_bar_top15.png",
        "Protein-site features driving compatibility",
    ),
    (
        "B",
        "Generator Attention",
        ROOT / "explainable" / "02_generator_attention" / "cross_attn_residue_importance.png",
        "Residues guiding DNA generation",
    ),
    (
        "C",
        "KD Validation",
        ROOT / "explainable" / "04_kd_validation" / "kd_pred_vs_actual.png",
        "Predicted affinity vs experimental KD",
    ),
    (
        "D",
        "DNA Latent Space",
        ROOT / "explainable" / "03_dna_latent_space" / "dna_tsne3d_kd.png",
        "Thrombin KD audit in DNA encoder space",
    ),
]

BEHAVIOR_PANELS = [
    (
        "A",
        "Scorer Feature Attribution",
        ROOT / "explainable" / "01_scorer_shap" / "shap_bar_top15.png",
        "Which protein-site features move the score?",
    ),
    (
        "B",
        "Embedding KD Signal",
        ROOT / "explainable" / "04_kd_validation" / "embedding_diagnostics" / "embedding_signal_summary.png",
        "Which intermediate embedding preserves KD locality?",
    ),
    (
        "C",
        "Embedding Locality",
        ROOT / "explainable" / "04_kd_validation" / "embedding_diagnostics" / "embedding_knn_kd_consistency.png",
        "Can nearby embeddings predict nearby KD?",
    ),
    (
        "D",
        "Golden-Case Inference",
        ROOT / "explainable" / "05_e2e_behavior_validation" / "golden_case_score_plot.png",
        "Do biological controls behave as expected?",
    ),
]

FINAL_DEFENSE_PANELS = [
    (
        "A",
        "Scorer SHAP",
        ROOT / "explainable" / "01_scorer_shap" / "shap_bar_top15.png",
        "Protein-site features used by the scorer",
    ),
    (
        "B",
        "Generator Attention",
        ROOT / "explainable" / "02_generator_attention" / "cross_attn_residue_importance.png",
        "Residue-level conditioning during DNA generation",
    ),
    (
        "C",
        "Contact-Aware Attention",
        ROOT / "explainable" / "02_generator_attention" / "contact_aware" / "all_sites_contact_attention_summary.png",
        "Attention is not yet a direct contact detector",
    ),
    (
        "D",
        "KD Validation",
        ROOT / "explainable" / "04_kd_validation" / "kd_pred_vs_actual.png",
        "Model output tracks experimental affinity",
    ),
    (
        "E",
        "DNA Latent Space",
        ROOT / "explainable" / "03_dna_latent_space" / "dna_tsne3d_kd.png",
        "Thrombin KD audit in DNA representation space",
    ),
    (
        "F",
        "Embedding KNN",
        ROOT / "explainable" / "04_kd_validation" / "embedding_diagnostics" / "embedding_knn_kd_consistency.png",
        "Nearby embeddings preserve nearby KD",
    ),
    (
        "G",
        "Protein-Site Rules",
        ROOT / "explainable" / "07_rule_based_site_feature_validation" / "figures" / "rule_feature_correlation_heatmap.png",
        "Residue chemistry and geometry correlate with output",
    ),
    (
        "H",
        "SHAP + Rule Alignment",
        ROOT / "explainable" / "07_rule_based_site_feature_validation" / "figures" / "shap_rule_feature_alignment.png",
        "Model attribution aligns with interpretable features",
    ),
    (
        "I",
        "E2E Controls",
        ROOT / "explainable" / "05_e2e_behavior_validation" / "golden_case_score_plot.png",
        "Controlled inputs reveal strengths and failure modes",
    ),
]


def render_panel(panels, output_name: str, title: str) -> None:
    missing = [str(path) for _, _, path, _ in panels if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing panel source files:\n" + "\n".join(missing))

    fig, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)
    for ax, (label, panel_title, path, subtitle) in zip(axes.flat, panels):
        img = mpimg.imread(path)
        ax.imshow(img)
        ax.axis("off")
        ax.text(
            0.01,
            0.99,
            label,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=18,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "#222222", "boxstyle": "square,pad=0.25"},
        )
        ax.set_title(f"{panel_title}\n{subtitle}", fontsize=12, fontweight="bold", pad=8)

    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.savefig(OUT_DIR / output_name, bbox_inches="tight")
    plt.close(fig)


def render_final_defense_panel() -> None:
    missing = [str(path) for _, _, path, _ in FINAL_DEFENSE_PANELS if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing panel source files:\n" + "\n".join(missing))

    fig, axes = plt.subplots(3, 3, figsize=(20, 16), constrained_layout=True)
    for ax, (label, panel_title, path, subtitle) in zip(axes.flat, FINAL_DEFENSE_PANELS):
        img = mpimg.imread(path)
        ax.imshow(img)
        ax.axis("off")
        ax.text(
            0.01,
            0.99,
            f"{label}. {panel_title}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=12,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 4},
        )
        ax.text(
            0.01,
            0.04,
            subtitle,
            transform=ax.transAxes,
            va="bottom",
            ha="left",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 3},
        )

    fig.suptitle(
        "Explainability and Visualization Evidence for the Aptamer Model",
        fontsize=18,
        fontweight="bold",
    )
    fig.savefig(OUT_DIR / "figure_ultimate_oral_defense_explainability_panel.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )
    render_panel(
        PANELS,
        "figure_xai_trust_chain_panel.png",
        "Explainability Trust Chain for Structure-Conditioned Aptamer Modeling",
    )
    render_panel(
        BEHAVIOR_PANELS,
        "figure_model_behavior_diagnostics_panel.png",
        "Model Behavior Diagnostics from Attribution, Embeddings, and Inference",
    )
    render_final_defense_panel()


if __name__ == "__main__":
    main()
