from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.modeling.data.generator_data import clean_dna_sequence, decode_generator_tokens, seq_len_to_bin
from scripts.modeling.inference.design_pipeline import _build_site_graphs
from scripts.modeling.inference.generator_inference import AptamerGenerator
from scripts.modeling.inference.predictor import AptamerPredictor
from scripts.xai.generator_attn_extractor import CrossAttentionExtractor


def _residue_labels(site: dict) -> list[str]:
    graph = site["graph"]
    meta = site.get("graph_meta", {}) or {}
    for key in ("residue_labels", "residue_ids", "node_residue_ids", "residue_keys"):
        values = graph.get(key) or meta.get(key)
        if values:
            return [str(v) for v in values]
    n = int(graph.get("x_lock", graph.get("x")).shape[0])
    return [f"R{i + 1}" for i in range(n)]


def _site_embedding(predictor: AptamerPredictor, generator: AptamerGenerator, site_graph: dict):
    p_batch = predictor._prepare_protein(site_graph)
    use_multi = getattr(generator.cfg.generator, "use_multi_token_site", True)
    if use_multi and hasattr(predictor.model.protein_tower, "encode_dense"):
        max_nodes = int(getattr(generator.cfg.generator, "site_max_nodes", 128))
        return predictor.model.protein_tower.encode_dense(
            x_lock=p_batch["x_lock"],
            x_esm=p_batch["x_esm"],
            pos=p_batch["pos"],
            edge_index=p_batch["edge_index"],
            edge_attr=p_batch["edge_attr"],
            batch=p_batch["batch"],
            max_nodes=max_nodes,
        )
    return predictor.model.encode_protein(p_batch), None


def main(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device_arg = args.device
    if device_arg == "cuda" and not torch.cuda.is_available():
        device_arg = "cpu"

    predictor = AptamerPredictor(args.scorer_ckpt, device=device_arg)
    generator = AptamerGenerator(args.generator_ckpt, scorer_checkpoint_path=None, device=device_arg)

    sites = _build_site_graphs(
        complex_path=Path(args.complex_path),
        pure_path=Path(args.pure_path),
        runtime_root=out_dir / "runtime",
        esm_backend=args.esm_backend,
        esm_model_name=args.esm_model_name,
        esm_device=args.esm_device,
        esm2_target_dim=64,
        strict_physics=False,
        apbs_exe=args.apbs_exe,
        seed=args.seed,
        residue_keys=args.residue_keys,
    )
    if not sites:
        raise RuntimeError("No site graphs could be built for attention extraction.")
    site = sites[int(args.site_index)]
    site_emb, site_mask = _site_embedding(predictor, generator, site["graph"])
    labels = _residue_labels(site)
    if site_mask is not None:
        valid_n = int(site_mask[0].sum().item())
        labels = labels[:valid_n]

    heatmaps = []
    sequences = []
    extractor = CrossAttentionExtractor(generator.model, module_name_fragment="cross_attn")
    length_bin = torch.tensor(seq_len_to_bin(args.target_length), dtype=torch.long, device=generator.device) if args.target_length > 0 else None

    for i in range(args.n_sequences):
        with extractor:
            tokens = generator.model.generate(
                site_emb=site_emb,
                site_mask=site_mask,
                length_bin=length_bin,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                num_return_sequences=1,
            )
        seq = clean_dna_sequence(decode_generator_tokens(tokens[0]))
        heatmap = extractor.get_aggregated_heatmap().numpy()
        if len(labels) and heatmap.shape[1] > len(labels):
            heatmap = heatmap[:, :len(labels)]
        if seq and heatmap.shape[0] > len(seq):
            heatmap = heatmap[:len(seq), :]
        sequences.append(seq)
        heatmaps.append(heatmap)
        print(f"Sequence {i + 1}: {seq}")

    np.save(out_dir / "heatmaps.npy", np.array(heatmaps, dtype=object), allow_pickle=True)
    np.save(out_dir / "residue_labels.npy", np.array(labels, dtype=object), allow_pickle=True)
    (out_dir / "sequences.txt").write_text("\n".join(sequences) + "\n", encoding="utf-8")
    print(f"Saved generator attention data to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scorer_ckpt", required=True)
    parser.add_argument("--generator_ckpt", required=True)
    parser.add_argument("--complex_path", required=True)
    parser.add_argument("--pure_path", required=True)
    parser.add_argument("--n_sequences", type=int, default=5)
    parser.add_argument("--site_index", type=int, default=0)
    parser.add_argument("--target_length", type=int, default=30)
    parser.add_argument("--max_new_tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--esm_backend", default="none")
    parser.add_argument("--esm_model_name", default="esm2_t30_150M_UR50D")
    parser.add_argument("--esm_device", default="cpu")
    parser.add_argument("--apbs_exe", default=str(Path(__file__).resolve().parents[2] / "third_party/APBS-3.0.0_Windows/bin/apbs.exe"))
    parser.add_argument("--residue_keys", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="06_inference/outputs/xai/generator")
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())

