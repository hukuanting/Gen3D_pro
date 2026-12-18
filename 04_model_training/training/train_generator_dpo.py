#!/usr/bin/env python
"""Phase 3: DPO reward refinement for the conditional generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.core.experiment_settings import (
    ACTIVE_GEN_DPO_PRESET,
    GEN_DPO_PRESETS,
    build_gen_dpo_config,
)
from scripts.modeling.models.generator_model import SiteConditionedGeneratorModel
from scripts.modeling.training import DPOTrainer, build_and_save_dpo_preferences
from scripts.modeling.utils.checkpoint import load_checkpoint


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generator Phase 3: DPO Refinement")
    ap.add_argument("--preset", type=str, default=ACTIVE_GEN_DPO_PRESET, choices=sorted(GEN_DPO_PRESETS.keys()))
    ap.add_argument("--init_ckpt", type=str, default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--output_dir", type=str, default="")
    ap.add_argument("--skip_build", action="store_true", help="Skip preference building if preferences.parquet already exists.")
    ap.add_argument("--print_config", action="store_true")
    args = ap.parse_args()

    cfg = build_gen_dpo_config(args.preset)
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

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pref_path = out_dir / "preferences.parquet"

    if args.skip_build and pref_path.exists():
        print(f"[DPO] Loading existing preferences from {pref_path}")
        import pandas as pd

        pref_df = pd.read_parquet(pref_path)
    else:
        print("[DPO] Building preference pairs...")
        pref_path = build_and_save_dpo_preferences(cfg, output_path=pref_path)
        import pandas as pd

        pref_df = pd.read_parquet(pref_path)
    print(f"[DPO] Preference pairs: {len(pref_df)}")

    if len(pref_df) == 0:
        raise SystemExit("[DPO] No preference pairs generated. Cannot train.")

    # For frozen_init, DPOTrainer now constructs the frozen reference from
    # cfg.init_ckpt internally. external_ckpt remains supported here.
    reference_model = None
    if cfg.reference_mode == "external_ckpt" and str(cfg.reference_ckpt).strip():
        ref_ckpt = load_checkpoint(cfg.reference_ckpt, "cpu")
        reference_model = SiteConditionedGeneratorModel(cfg.generator)
        state = ref_ckpt.get("generator_state_dict") or ref_ckpt.get("model_state_dict", {})
        reference_model.load_state_dict(state, strict=False)

    trainer = DPOTrainer(cfg, reference_model=reference_model)
    trainer.run(pref_df)
