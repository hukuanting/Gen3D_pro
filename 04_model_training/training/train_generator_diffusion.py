#!/usr/bin/env python
"""Train the site-conditioned discrete diffusion aptamer generator."""

from __future__ import annotations

import argparse
import json

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.core.experiment_settings import (
    ACTIVE_GEN_DIFFUSION_PRESET,
    GEN_DIFFUSION_PRESETS,
    build_gen_diffusion_config,
)
from scripts.modeling.training import DiffusionGeneratorTrainer


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generator Phase 2b: Site-Conditioned Discrete Diffusion")
    ap.add_argument("--preset", type=str, default=ACTIVE_GEN_DIFFUSION_PRESET, choices=sorted(GEN_DIFFUSION_PRESETS.keys()))
    ap.add_argument("--init_ckpt", type=str, default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--output_dir", type=str, default="")
    ap.add_argument("--conditioning_mode", choices=["frozen_scorer", "raw_site"], default="")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--max_pretrain_rows", type=int, default=-1)
    ap.add_argument("--max_train_rows", type=int, default=-1)
    ap.add_argument("--max_val_rows", type=int, default=-1)
    ap.add_argument("--num_workers", type=int, default=-1)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--print_config", action="store_true")
    args = ap.parse_args()

    cfg = build_gen_diffusion_config(args.preset)
    if args.resume and args.init_ckpt:
        raise SystemExit("Use either --resume or --init_ckpt, not both.")
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.init_ckpt:
        cfg.init_ckpt = args.init_ckpt
    if args.conditioning_mode:
        cfg.conditioning_mode = args.conditioning_mode
    if args.epochs > 0:
        cfg.epochs = int(args.epochs)
    if args.max_pretrain_rows >= 0:
        cfg.max_pretrain_rows = int(args.max_pretrain_rows)
    if args.max_train_rows >= 0:
        cfg.max_train_rows = int(args.max_train_rows)
    if args.max_val_rows >= 0:
        cfg.max_val_rows = int(args.max_val_rows)
    if args.num_workers >= 0:
        cfg.num_workers = int(args.num_workers)
    cfg.resume = bool(args.resume)
    if args.print_config:
        print(json.dumps(cfg.to_dict(), indent=2))
        raise SystemExit(0)

    trainer = DiffusionGeneratorTrainer(cfg, device=args.device)
    trainer.run()
