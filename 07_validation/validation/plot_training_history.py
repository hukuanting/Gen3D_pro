from __future__ import annotations

import argparse
from pathlib import Path

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.modeling.utils.training_artifacts import load_history


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=str, help="Training output directory containing history.json/history.csv")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    history = load_history(run_dir)
    if not history:
        raise RuntimeError(f"No history rows found in {run_dir}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def plot_series(filename: str, title: str, keys: list[str]) -> None:
        xs = [row.get("epoch") for row in history if "epoch" in row]
        fig, ax = plt.subplots(figsize=(7, 4))
        plotted = False
        for key in keys:
            ys = [row.get(key) for row in history]
            valid = [(x, y) for x, y in zip(xs, ys) if isinstance(y, (int, float))]
            if not valid:
                continue
            ax.plot([x for x, _ in valid], [y for _, y in valid], marker="o", label=key)
            plotted = True
        if plotted:
            ax.legend()
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(run_dir / filename, dpi=160)
        plt.close(fig)

    plot_series("loss_curve.png", "Loss", ["train_loss", "val_loss", "val_loss_ref"])
    plot_series(
        "accuracy_curve.png",
        "Accuracy / Quality",
        [
            "train_pair_acc",
            "val_pair_acc",
            "val_site_acc",
            "val_hotspot_acc",
            "val_kd_r",
            "val_pair_same_acc",
        ],
    )
    plot_series("lr_temp_curve.png", "LR / Temperature", ["lr", "seq_map_temp"])
    print(f"[OK] Saved plots to {run_dir}")


if __name__ == "__main__":
    main()
