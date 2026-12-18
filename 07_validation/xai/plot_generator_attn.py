from __future__ import annotations

"""CLI wrapper for generator attention figures.

實際 heatmap/bar rendering 集中在 `scripts.xai.visualization.attention`。
"""

import argparse
from pathlib import Path

import numpy as np

from scripts.xai.visualization.attention import render_generator_attention_figures


def main(args):
    heatmaps = [np.asarray(h, dtype=np.float32) for h in np.load(args.heatmaps, allow_pickle=True)]
    residues = [str(x) for x in np.load(args.residues, allow_pickle=True).tolist()]
    sequences = [line.strip() for line in Path(args.sequences).read_text(encoding="utf-8").splitlines() if line.strip()]
    render_generator_attention_figures(heatmaps, sequences, residues, Path(args.output_dir))
    print(f"Saved generator figures to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--heatmaps", required=True)
    parser.add_argument("--residues", required=True)
    parser.add_argument("--sequences", required=True)
    parser.add_argument("--output_dir", default="06_inference/outputs/xai/generator")
    main(parser.parse_args())
