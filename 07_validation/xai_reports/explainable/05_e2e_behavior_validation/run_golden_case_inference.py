from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.modeling.inference.predictor import AptamerPredictor

TASK_DIR = Path(__file__).resolve().parent
KD_RESULTS = ROOT / "explainable" / "04_kd_validation" / "kd_results.csv"
GOLDEN_CASES = TASK_DIR / "golden_cases.csv"
CHECKPOINT = ROOT.parents[1] / "05_model_output/checkpoints" / "finetune_all_official_v6" / "best.pt"


def select_graphs() -> dict[str, dict[str, str]]:
    cols = ["target_name", "sample_id", "graph_path_resolved"]
    df = pd.read_csv(KD_RESULTS, usecols=cols)
    thrombin = df[df["target_name"].astype(str).str.contains("Thrombin", case=False, na=False)].iloc[0]
    unrelated = df[~df["target_name"].astype(str).str.contains("Thrombin", case=False, na=False)].iloc[0]
    return {
        "thrombin": {
            "target_name": str(thrombin["target_name"]),
            "sample_id": str(thrombin["sample_id"]),
            "graph_path": str(thrombin["graph_path_resolved"]),
        },
        "unrelated": {
            "target_name": str(unrelated["target_name"]),
            "sample_id": str(unrelated["sample_id"]),
            "graph_path": str(unrelated["graph_path_resolved"]),
        },
    }


def plot_results(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, metric, title in [
        (axes[0], "compatibility_score", "Compatibility Score"),
        (axes[1], "kd_proxy", "KD Proxy"),
    ]:
        pivot = df.pivot_table(index="case_id", columns="site_label", values=metric, aggfunc="mean")
        pivot = pivot.loc[df.drop_duplicates("case_id")["case_id"]]
        x = range(len(pivot))
        width = 0.38
        ax.bar([i - width / 2 for i in x], pivot["thrombin"], width=width, label="Thrombin site", color="#E84B3C")
        ax.bar([i + width / 2 for i in x], pivot["unrelated"], width=width, label="Unrelated site", color="#3A7EBD")
        ax.set_xticks(list(x))
        ax.set_xticklabels(pivot.index, rotation=45, ha="right", fontsize=8)
        ax.set_title(title, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle("Golden-Case Scorer Inference Across Target Sites", fontweight="bold")
    fig.savefig(TASK_DIR / "golden_case_score_plot.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = AptamerPredictor(CHECKPOINT, device=device)
    cases = pd.read_csv(GOLDEN_CASES)
    graphs = select_graphs()
    rows = []
    for site_label, info in graphs.items():
        graph = torch.load(info["graph_path"], map_location=predictor.device)
        preds = predictor.predict(graph, cases["sequence"].tolist(), batch_size=32)
        for case, pred in zip(cases.to_dict("records"), preds):
            rows.append(
                {
                    **case,
                    "site_label": site_label,
                    "site_target_name": info["target_name"],
                    "site_sample_id": info["sample_id"],
                    "compatibility_score": pred["compatibility_score"],
                    "kd_proxy": pred["kd_proxy"],
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(TASK_DIR / "golden_case_inference_results.csv", index=False)
    plot_results(out)

    summary = {
        "device": device,
        "n_cases": int(len(cases)),
        "n_predictions": int(len(out)),
        "thrombin_site": graphs["thrombin"],
        "unrelated_site": graphs["unrelated"],
        "outputs": [
            "golden_case_inference_results.csv",
            "golden_case_score_plot.png",
        ],
    }
    (TASK_DIR / "golden_case_inference_summary.json").write_text(pd.Series(summary).to_json(indent=2), encoding="utf-8")
    print(f"Saved golden-case inference outputs to {TASK_DIR}")


if __name__ == "__main__":
    main()
