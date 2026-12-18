from __future__ import annotations

import shutil
import unittest
from pathlib import Path

import pandas as pd
import torch

from scripts.modeling.config.diffusion_config import DiffusionGeneratorConfig
from scripts.modeling.data.diffusion_generator_data import (
    DIFFUSION_VOCAB,
    DiffusionGeneratorDataset,
    collate_diffusion_generator,
    decode_diffusion_tokens,
)
from scripts.modeling.models.diffusion_generator_model import (
    SiteConditionedDiffusionGeneratorModel,
    corrupt_diffusion_tokens,
)


def _synthetic_graph(num_nodes: int = 4) -> dict:
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)
    return {
        "x": torch.randn(num_nodes, 33),
        "x_lock": torch.randn(num_nodes, 33),
        "x_esm": torch.randn(num_nodes, 64),
        "pos": torch.randn(num_nodes, 3),
        "edge_index": edge_index,
        "edge_attr": torch.randn(edge_index.size(1), 45),
    }


class DiffusionGeneratorTests(unittest.TestCase):
    def test_corruption_never_changes_padding(self):
        cfg = DiffusionGeneratorConfig(num_diffusion_steps=8)
        clean = torch.tensor([[1, 2, 3, 0, 0], [4, 3, 2, 1, 0]], dtype=torch.long)
        mask = clean.ne(0)
        t = torch.tensor([7, 7], dtype=torch.long)
        noisy, corrupt_mask = corrupt_diffusion_tokens(clean, mask, t, cfg)
        self.assertTrue(torch.equal(noisy[~mask], torch.zeros_like(noisy[~mask])))
        self.assertFalse(bool(corrupt_mask[~mask].any()))

    def test_model_loss_and_sampling_with_raw_site_conditioning(self):
        cfg = DiffusionGeneratorConfig(
            hidden_dim=64,
            site_emb_dim=64,
            num_layers=2,
            num_heads=4,
            dim_feedforward=128,
            max_seq_len=16,
            raw_lock_dim=33,
            raw_esm_dim=64,
            num_diffusion_steps=8,
        )
        model = SiteConditionedDiffusionGeneratorModel(cfg)
        clean = torch.tensor([[1, 2, 3, 4, 1, 2], [4, 3, 2, 1, 0, 0]], dtype=torch.long)
        token_mask = clean.ne(0)
        raw_site = {
            "x_lock": torch.randn(2, 5, 33),
            "x_esm": torch.randn(2, 5, 64),
            "pos": torch.randn(2, 5, 3),
            "node_mask": torch.ones(2, 5, dtype=torch.bool),
        }
        loss, metrics = model.denoising_loss(clean, token_mask, raw_site=raw_site, t_max=0)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("token_acc", metrics)
        self.assertEqual(metrics["t_max"], 0.0)
        toks = model.sample(lengths=torch.tensor([6, 4]), raw_site=raw_site, guidance_scale=1.0)
        self.assertEqual(tuple(toks.shape), (2, 6))
        seq = decode_diffusion_tokens(toks[0])
        self.assertGreaterEqual(len(seq), 1)

    def test_dataset_resolves_graph_path_fallback_and_collates(self):
        root = Path("04_model_training/modeling/tests/_tmp_diffusion_generator")
        if root.exists():
            shutil.rmtree(root)
        (root / "graphs").mkdir(parents=True, exist_ok=True)
        try:
            graph_path = root / "graphs" / "sample_1.pt"
            torch.save(_synthetic_graph(), graph_path)
            meta_path = root / "metadata.parquet"
            pd.DataFrame(
                [
                    {
                        "sample_id": "sample_1",
                        "record_id": "record_1",
                        "graph_path": "",
                        "aptamer_sequence_model": "ACGTACGTACGTACG",
                    }
                ]
            ).to_parquet(meta_path, index=False)
            ds = DiffusionGeneratorDataset(meta_path, min_seq_len=15, max_seq_len=80)
            self.assertEqual(len(ds), 1)
            item = ds[0]
            self.assertEqual(item["tokens"][0], DIFFUSION_VOCAB["A"])
            batch = collate_diffusion_generator([item], site_max_nodes=8)
            self.assertEqual(tuple(batch["tokens"].shape), (1, 15))
            self.assertIn("graph", batch)
            self.assertIn("raw_site", batch)
            lean_batch = collate_diffusion_generator(
                [item],
                site_max_nodes=8,
                include_graph=True,
                include_raw_site=False,
                keep_graphs=False,
            )
            self.assertIn("graph", lean_batch)
            self.assertNotIn("raw_site", lean_batch)
            self.assertNotIn("graphs", lean_batch)
        finally:
            if root.exists():
                shutil.rmtree(root)

    def test_dataset_does_not_treat_current_directory_as_graph_file(self):
        root = Path("04_model_training/modeling/tests/_tmp_diffusion_generator_dot")
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)
        try:
            meta_path = root / "metadata.parquet"
            pd.DataFrame(
                [
                    {
                        "sample_id": "missing_sample",
                        "record_id": "record_1",
                        "graph_path": ".",
                        "aptamer_sequence_model": "ACGTACGTACGTACG",
                    }
                ]
            ).to_parquet(meta_path, index=False)
            ds = DiffusionGeneratorDataset(meta_path, min_seq_len=15, max_seq_len=80)
            self.assertEqual(len(ds), 0)
        finally:
            if root.exists():
                shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
