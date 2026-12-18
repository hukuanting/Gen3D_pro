from __future__ import annotations

import unittest

import torch

from scripts.modeling.config.generator_config import GeneratorConfig
from scripts.modeling.models.generator_model import SiteConditionedGeneratorModel, _build_causal_mask


class GeneratorModelTests(unittest.TestCase):
    def test_causal_mask_upper_triangle(self):
        mask = _build_causal_mask(4, torch.device("cpu"))
        self.assertEqual(mask.shape, (4, 4))
        self.assertTrue(torch.isfinite(mask.diag()).all())
        self.assertTrue(torch.isneginf(mask[0, 1]))
        self.assertTrue(torch.isneginf(mask[1, 3]))
        self.assertEqual(float(mask[3, 0]), 0.0)

    def test_conditioned_forward_shapes(self):
        cfg = GeneratorConfig(
            embed_dim=32,
            hidden_dim=64,
            num_layers=3,
            num_heads=4,
            dim_feedforward=128,
            max_seq_len=32,
            site_emb_dim=256,
        )
        model = SiteConditionedGeneratorModel(cfg)
        tokens = torch.tensor(
            [
                [cfg.bos_token_id, 1, 2, 3, cfg.eos_token_id],
                [cfg.bos_token_id, 3, 4, cfg.eos_token_id, cfg.pad_token_id],
            ],
            dtype=torch.long,
        )
        site_emb = torch.randn(2, cfg.site_emb_dim)
        logits = model(tokens, site_emb=site_emb)
        self.assertEqual(logits.shape, (2, 5, cfg.vocab_size))

    def test_unconditional_generate(self):
        cfg = GeneratorConfig(
            embed_dim=32,
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            dim_feedforward=96,
            max_seq_len=16,
        )
        model = SiteConditionedGeneratorModel(cfg)
        toks = model.generate(site_emb=None, num_return_sequences=3, max_new_tokens=8)
        self.assertEqual(toks.ndim, 2)
        self.assertEqual(toks.size(0), 3)
        self.assertGreaterEqual(toks.size(1), 1)

    def test_beam_search_contract(self):
        cfg = GeneratorConfig(
            embed_dim=32,
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            dim_feedforward=96,
            max_seq_len=16,
        )
        model = SiteConditionedGeneratorModel(cfg)
        toks = model.beam_search(site_emb=None, beam_width=3, max_new_tokens=8, num_return_sequences=2)
        self.assertEqual(toks.ndim, 2)
        self.assertGreaterEqual(toks.size(0), 1)
        self.assertLessEqual(toks.size(0), 2)
        self.assertGreaterEqual(toks.size(1), 1)


if __name__ == "__main__":
    unittest.main()
