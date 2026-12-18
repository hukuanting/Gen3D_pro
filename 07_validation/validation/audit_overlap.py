"""Reproduce aggregate overlap counts without loading checkpoint or graph contents."""
import hashlib
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scripts.modeling.data.integrity import preference_holdout
from scripts.modeling.data.integrity import grouped_holdout, resolve_graph_paths, sequence_keys


def audit():
    root = Path("03_training_data/finetune")
    path = root / "metadata.parquet"
    rows = pd.read_parquet(path)
    print(platform.python_version(), pd.__version__, np.__version__)
    print("Metadata SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    for key, df in [("positive", rows), ("negative", pd.read_parquet(root / "negatives/negative_samples.parquet"))]:
        print(key, len(df), "direct", sum(Path(x).is_file() for x in df.graph_path),
              "resolved", len(resolve_graph_paths(df, root)))
    pre = pd.read_parquet("03_training_data/pretrain/metadata.parquet", columns=["dna_sequence"])
    print("pretrain rows", len(pre), "unique DNA", pre.dna_sequence.nunique())
    print("rows parents groups sequences")
    for name, df in rows.groupby("branch"):
        print(name, len(df), df.parent_record_id.nunique(), df.split_group.nunique(), sequence_keys(df).nunique())
    eligible = rows.loc[rows.enable_sequence_loss.eq(1)].copy()
    print("sequence loss eligible", len(eligible))
    by_parent = eligible.groupby("parent_record_id")
    print("parents / multisite / multiple labels", len(by_parent),
          by_parent.size().gt(1).sum(), by_parent.aptamer_sequence_model.nunique().gt(1).sum())
    print("groups / multiple sequences", eligible.split_group.nunique(),
          eligible.groupby("split_group").aptamer_sequence_model.nunique().gt(1).sum())
    pref = pd.read_parquet("05_model_output/checkpoints/generator_dpo_official_v4/preferences.parquet",
                           columns=["sample_id"])
    perm = torch.randperm(len(pref), generator=torch.Generator().manual_seed(42)).tolist()
    split = len(pref) - round(0.1*len(pref))
    for label, (a,b) in [("random", (pref.iloc[perm[:split]], pref.iloc[perm[split:]])),
                         ("site", preference_holdout(pref, 42))]:
        print("DPO unfiltered", label, len(a), len(b), "shared IDs", len(set(a.sample_id)&set(b.sample_id)))

    print("seed method train val seen-parent seen-group seen-uniprot seen-sequence pretrain-sequence")
    for seed in (42, 1352, 2026):
        for name, df in [("legacy", rows), ("eligible", eligible), ("component", eligible)]:
            if name == "component":
                train, val = grouped_holdout(df, seed)
            else:
                val = df.sample(frac=0.1, random_state=seed)
                train = df.drop(index=val.index)
            counts = [int((val[k].ne("") & val[k].isin(train[k])).sum())
                      for k in ("parent_record_id", "split_group", "uniprot_id")]
            print(seed, name, len(train), len(val), *counts,
                  sequence_keys(val).isin(sequence_keys(train)).sum(),
                  sequence_keys(val).isin(pre.dna_sequence.str.upper()).sum())


if __name__ == "__main__":
    audit()
