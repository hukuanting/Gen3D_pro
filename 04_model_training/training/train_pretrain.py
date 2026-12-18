#!/usr/bin/env python
import argparse
import json

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.core.experiment_settings import ACTIVE_PRETRAIN_PRESET, PRETRAIN_PRESETS, build_pretrain_config
from scripts.modeling.training import PretrainRunner

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", type=str, default=ACTIVE_PRETRAIN_PRESET, choices=sorted(PRETRAIN_PRESETS.keys()))
    ap.add_argument("--init_ckpt", type=str, default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--output_dir", type=str, default="")
    ap.add_argument("--print_config", action="store_true")
    args = ap.parse_args()

    cfg = build_pretrain_config(args.preset)
    if args.resume and args.init_ckpt:
        raise SystemExit("Use either --resume or --init_ckpt, not both.")
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.init_ckpt:
        cfg.init_ckpt = args.init_ckpt
    cfg.resume = args.resume
    if args.print_config:
        print(json.dumps(cfg.to_dict(), indent=2))
        raise SystemExit(0)

    runner = PretrainRunner(cfg)
    runner.run()
