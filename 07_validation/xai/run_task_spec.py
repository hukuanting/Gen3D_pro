"""Orchestrator for `xai_agent_task_spec.md`.

執行順序符合 spec：先跑圖 1 conditioning validation，再視參數跑圖 2
residue ablation。實驗邏輯分散在專責 module，本檔只負責 CLI 編排。
"""

from __future__ import annotations

import argparse
import json
import logging

from scripts.xai.conditioning_validation import run_conditioning_validation
from scripts.xai.residue_ablation import run_residue_ablation


def main(args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    result: dict[str, dict] = {}
    if args.stage in {"fig1", "both"}:
        result["fig1"] = run_conditioning_validation(
            generator_ckpt=args.generator_ckpt,
            scorer_ckpt=args.scorer_ckpt,
            metadata_path=args.metadata_path,
            cross_pairs_path=args.cross_pairs_path,
            cross_graph_dir=args.cross_graph_dir,
            cross_pool_size=args.cross_pool_size,
            output_dir=args.output_dir,
            n_samples=args.fig1_samples,
            k_per_condition=args.k_per_condition,
            seed=args.seed,
            device=args.device,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            scorer_batch_size=args.scorer_batch_size,
        )
    if args.stage in {"fig2", "both"}:
        result["fig2"] = run_residue_ablation(
            generator_ckpt=args.generator_ckpt,
            scorer_ckpt=args.scorer_ckpt,
            metadata_path=args.metadata_path,
            output_dir=args.output_dir,
            n_samples=args.fig2_samples,
            seed=args.seed,
            device=args.device,
            min_seq_len=args.min_seq_len,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run XAI task-spec Figure 1 and/or Figure 2.")
    parser.add_argument("--stage", choices=["fig1", "fig2", "both"], default="both")
    parser.add_argument("--generator_ckpt", default="05_model_output/checkpoints/generator_dpo_official_v4/best.pt")
    parser.add_argument("--scorer_ckpt", default="05_model_output/checkpoints/finetune_all_official_v6/best.pt")
    parser.add_argument("--metadata_path", default="")
    parser.add_argument("--cross_pairs_path", default="03_training_data/pretrain/pairs.parquet")
    parser.add_argument("--cross_graph_dir", default="03_training_data/pretrain/graphs")
    parser.add_argument("--cross_pool_size", type=int, default=5000)
    parser.add_argument("--output_dir", default="06_inference/outputs/xai")
    parser.add_argument("--fig1_samples", type=int, default=300)
    parser.add_argument("--fig2_samples", type=int, default=100)
    parser.add_argument("--k_per_condition", type=int, default=1)
    parser.add_argument("--scorer_batch_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--min_seq_len", type=int, default=5)
    main(parser.parse_args())
