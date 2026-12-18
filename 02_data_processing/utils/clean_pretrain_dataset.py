import argparse
import os
import shutil
from pathlib import Path

import pandas as pd


def _load_pairs(pairs_dir: Path) -> pd.DataFrame:
    pq = pairs_dir / "hard_negative_pairs.parquet"
    csv = pairs_dir / "hard_negative_pairs.csv"
    if pq.exists():
        return pd.read_parquet(pq)
    if csv.exists():
        return pd.read_csv(csv)
    raise FileNotFoundError(f"pairs file not found under {pairs_dir}")


def _safe_link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default=r"experiments/sandbox\full_pretrain_dataset")
    ap.add_argument("--output_root", default=r"experiments/sandbox\full_pretrain_dataset_clean")
    ap.add_argument("--min_anchor_count", type=int, default=1)
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    output_root = Path(args.output_root).resolve()
    graphs_dir = dataset_root / "graphs"
    pairs_dir = dataset_root / "hard_neg"
    meta_path = dataset_root / "metadata.parquet"

    if not graphs_dir.exists():
        raise FileNotFoundError(f"graphs dir missing: {graphs_dir}")
    if not pairs_dir.exists():
        raise FileNotFoundError(f"pairs dir missing: {pairs_dir}")

    df_pairs = _load_pairs(pairs_dir)
    required = {"anchor_sample_id", "negative_sample_id"}
    if not required.issubset(set(df_pairs.columns)):
        raise RuntimeError(f"pairs missing required columns: {sorted(required)}")

    graph_ids = {p.stem for p in graphs_dir.glob("*.pt")}
    keep = df_pairs["anchor_sample_id"].isin(graph_ids) & df_pairs["negative_sample_id"].isin(graph_ids)
    df_pairs = df_pairs[keep].reset_index(drop=True)

    # Positive sample table: one row per anchor with its negatives (list)
    positives = (
        df_pairs.groupby("anchor_sample_id", as_index=False)
        .agg(
            negative_sample_ids=("negative_sample_id", list),
            negative_count=("negative_sample_id", "count"),
        )
        .reset_index(drop=True)
    )
    positives = positives[positives["negative_count"] >= int(args.min_anchor_count)]

    # Attach metadata if available
    if meta_path.exists():
        df_meta = pd.read_parquet(meta_path)
        if "sample_id" in df_meta.columns:
            df_meta["sample_id"] = df_meta["sample_id"].astype(str)
            positives = positives.merge(
                df_meta,
                how="left",
                left_on="anchor_sample_id",
                right_on="sample_id",
                suffixes=("", "_meta"),
            )
            positives = positives.drop(columns=[c for c in ["sample_id"] if c in positives.columns])

    # Prepare output
    if output_root.exists():
        shutil.rmtree(output_root, ignore_errors=True)
    (output_root / "graphs").mkdir(parents=True, exist_ok=True)

    # Copy graphs referenced by positives or negatives
    keep_ids = set(positives["anchor_sample_id"].tolist())
    keep_ids.update(x for xs in positives["negative_sample_ids"].tolist() for x in xs)
    for sid in keep_ids:
        src = graphs_dir / f"{sid}.pt"
        if src.exists():
            _safe_link(src, output_root / "graphs" / src.name)

    # Save tables
    positives.to_parquet(output_root / "positive_samples.parquet", index=False)
    df_pairs.to_parquet(output_root / "pairs.parquet", index=False)

    print(f"[OK] output={output_root}")
    print(f"[OK] graphs={len(list((output_root / 'graphs').glob('*.pt')))}")
    print(f"[OK] positives={len(positives)} pairs={len(df_pairs)}")


if __name__ == "__main__":
    main()
