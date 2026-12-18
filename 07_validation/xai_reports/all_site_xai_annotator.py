from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESIDUE_XAI_SCRIPT = PROJECT_ROOT / "07_validation/xai_reports" / "residue_level_xai.py"


def find_site_graphs(design_dir: Path) -> dict[str, Path]:
    graphs: dict[str, Path] = {}
    for path in design_dir.rglob("site_graph.pt"):
        site_id = path.parent.name
        graphs[site_id] = path
    return graphs


def load_residue_summary(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("summary", data)


def annotate_ranked_table(
    checkpoint: Path,
    design_dir: Path,
    ranked_csv: Path,
    output_csv: Path,
    output_dir: Path,
    top_n: int,
    device: str,
    ig_steps: int,
) -> Path:
    df = pd.read_csv(ranked_csv)
    if df.empty:
        raise RuntimeError(f"Ranked CSV is empty: {ranked_csv}")
    site_graphs = find_site_graphs(design_dir)
    if not site_graphs:
        raise RuntimeError(f"No site_graph.pt files found under {design_dir}")

    rows = df.head(max(1, int(top_n))).copy()
    site_ids = sorted(site_graphs.keys())
    annotations: dict[str, dict[str, str | float]] = {}

    for row_idx, row in rows.iterrows():
        sequence = str(row["sequence"])
        for site_id in site_ids:
            run_dir = output_dir / f"rank_{row_idx + 1:03d}_{site_id}"
            cmd = [
                sys.executable,
                str(RESIDUE_XAI_SCRIPT),
                "--checkpoint",
                str(checkpoint),
                "--graph-path",
                str(site_graphs[site_id]),
                "--sequence",
                sequence,
                "--output-dir",
                str(run_dir),
                "--ig-steps",
                str(int(ig_steps)),
                "--top-residues",
                "8",
                "--device",
                device,
            ]
            subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
            summary = load_residue_summary(run_dir / "summary.json")
            prefix = f"rank_{row_idx + 1:03d}__{site_id}"
            annotations[prefix] = summary
            df.loc[row_idx, f"{site_id}__top_residues"] = ";".join(summary.get("top_residues", []))
            df.loc[row_idx, f"{site_id}__top_xlock_features"] = ";".join(summary.get("top_xlock_features", []))
            df.loc[row_idx, f"{site_id}__largest_occlusion_drop"] = float(summary.get("largest_occlusion_drop", 0.0))
            df.loc[row_idx, f"{site_id}__best_counterfactual_gain"] = float(summary.get("best_counterfactual_gain", 0.0))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    (output_dir / "all_site_xai_annotations.json").write_text(json.dumps(annotations, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_csv


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Annotate ranked all-site candidates with residue-level XAI summaries.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--design-dir", required=True, help="Design run output directory containing site_graph.pt files.")
    parser.add_argument("--ranked-csv", required=True, help="ranked_candidates_all_sites.csv or top candidate table.")
    parser.add_argument("--output-csv", default="")
    parser.add_argument("--output-dir", default="07_validation/xai_reports/outputs/all_site_xai_annotations")
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--ig-steps", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    return parser


def main(args: argparse.Namespace | None = None) -> Path:
    parser = build_arg_parser()
    ns = parser.parse_args() if args is None else args
    ranked_csv = Path(ns.ranked_csv)
    output_dir = Path(ns.output_dir)
    output_csv = Path(ns.output_csv) if ns.output_csv else output_dir / "ranked_candidates_all_sites_xai.csv"
    result = annotate_ranked_table(
        checkpoint=Path(ns.checkpoint),
        design_dir=Path(ns.design_dir),
        ranked_csv=ranked_csv,
        output_csv=output_csv,
        output_dir=output_dir,
        top_n=int(ns.top_n),
        device=str(ns.device),
        ig_steps=int(ns.ig_steps),
    )
    print(f"Annotated all-site table written to: {result}")
    return result


if __name__ == "__main__":
    main()
