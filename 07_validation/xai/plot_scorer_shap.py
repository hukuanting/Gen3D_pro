from __future__ import annotations

"""CLI wrapper for scorer SHAP figures.

實際 plotting 集中在 `scripts.xai.visualization.shap`；本檔只保留 CLI
相容性，避免 pipeline 與 rendering 耦合。
"""

import argparse
from pathlib import Path

import numpy as np

from scripts.xai.visualization.shap import render_scorer_shap_figures


def main(args):
    shap_values = np.load(args.shap_values)
    test_xlocks = np.load(args.test_xlocks)
    render_scorer_shap_figures(shap_values, test_xlocks, Path(args.output_dir))
    print(f"Saved scorer figures to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shap_values", required=True)
    parser.add_argument("--test_xlocks", required=True)
    parser.add_argument("--output_dir", default="06_inference/outputs/xai/scorer")
    main(parser.parse_args())
