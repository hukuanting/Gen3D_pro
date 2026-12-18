#!/usr/bin/env python
from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.core.experiment_settings import (
    ACTIVE_FINETUNE_PRESET,
    ACTIVE_PRETRAIN_PRESET,
    build_finetune_config,
    build_pretrain_config,
)
from scripts.modeling.data.schema_validator import validate_finetune_data, validate_pretrain_data


def main() -> None:
    pre = build_pretrain_config(ACTIVE_PRETRAIN_PRESET)
    fin = build_finetune_config(ACTIVE_FINETUNE_PRESET)

    validate_pretrain_data(pre.graph_root, pre.metadata_path, pre.pair_file, pre.nt_supervision_path, raise_on_empty=True)

    fdir = Path(fin.feature_dir)
    meta_p = Path(fin.metadata_path) if fin.metadata_path else fdir / "metadata.parquet"
    pair_p = Path(fin.pair_file) if fin.pair_file else fdir / "negatives/hard_negative_pairs.parquet"
    neg_p = Path(fin.negative_samples_path) if fin.negative_samples_path else fdir / "negatives/negative_samples.parquet"
    validate_finetune_data(meta_p, pair_p, neg_p, raise_on_empty=True)

    summary = {
        "pretrain_preset": ACTIVE_PRETRAIN_PRESET,
        "finetune_preset": ACTIVE_FINETUNE_PRESET,
        "pretrain_output_dir": pre.output_dir,
        "finetune_output_dir": fin.output_dir,
        "pretrain_init_ckpt": pre.init_ckpt,
        "finetune_init_ckpt": fin.init_ckpt,
        "finetune_init_ckpt_exists": bool(fin.init_ckpt and Path(fin.init_ckpt).is_file()),
        "finetune_feature_dir": fin.feature_dir,
        "ready_for_pretrain": True,
        "ready_for_finetune": bool(fin.init_ckpt and Path(fin.init_ckpt).is_file()),
        "status": "ready",
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
