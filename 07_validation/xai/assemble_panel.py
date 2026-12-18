from __future__ import annotations

"""CLI wrapper for assembling XAI panel figures."""

import argparse

from scripts.xai.visualization.panel import render_combined_xai_panel


def main(args):
    output = render_combined_xai_panel(args.scorer_dir, args.generator_dir, args.output)
    print(f"Panel figure saved: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scorer_dir", default="06_inference/outputs/xai/scorer")
    parser.add_argument("--generator_dir", default="06_inference/outputs/xai/generator")
    parser.add_argument("--output", default="06_inference/outputs/xai/combined/figure_xai_panel.png")
    main(parser.parse_args())
