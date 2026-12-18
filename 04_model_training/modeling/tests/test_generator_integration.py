from __future__ import annotations

import shutil
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from torch.utils.data import DataLoader

from scripts.modeling.config.generator_config import DPOConfig, GeneratorConfig, GeneratorFinetuneConfig, GeneratorPretrainConfig
from scripts.modeling.config.model_config import PretrainRunConfig
from scripts.modeling.data.generator_data import ConditionalGeneratorDataset, collate_generator_conditional
from scripts.modeling.inference.design_pipeline import (
    _length_sweep_targets,
    _rank_single_site_candidates,
)
from scripts.modeling.inference.generator_inference import AptamerGenerator
from scripts.modeling.models.dual_tower import DualTowerModel
from scripts.modeling.models.generator_model import SiteConditionedGeneratorModel
from scripts.modeling.training.generator_trainer import (
    ConditionalGeneratorTrainer,
    DPOTrainer,
    DNALanguageModelTrainer,
    _BaseGeneratorTrainer,
    _build_conditional_generator_metadata,
    build_dpo_preference_dataframe,
)
from scripts.modeling.utils.checkpoint import build_checkpoint


@contextmanager
def _workspace_tempdir():
    base = Path("06_inference/outputs/test_tmp")
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"case_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _make_graph(num_nodes: int = 4) -> dict:
    edge_index = torch.tensor(
        [
            [0, 1, 1, 2, 2, 3, 1, 0, 2, 1, 3, 2],
            [1, 0, 2, 1, 3, 2, 0, 1, 1, 2, 2, 3],
        ],
        dtype=torch.long,
    )
    edge_attr = torch.randn(edge_index.size(1), 45, dtype=torch.float32)
    return {
        "x_lock": torch.randn(num_nodes, 33, dtype=torch.float32),
        "x_esm": torch.randn(num_nodes, 64, dtype=torch.float32),
        "pos": torch.randn(num_nodes, 3, dtype=torch.float32),
        "edge_index": edge_index,
        "edge_attr": edge_attr,
    }


def _write_dual_tower_ckpt(path: Path) -> None:
    cfg = PretrainRunConfig()
    model = DualTowerModel(cfg.protein, cfg.dna, cfg.heads)
    ckpt = build_checkpoint(
        epoch=0,
        protein_tower=model.protein_tower,
        dna_tower=model.dna_tower,
        compat_head=model.compat_head,
        kd_head=model.kd_head,
        struct_head=model.struct_head,
        seq_map_site_proj=model.seq_map_site_proj,
        seq_map_key_proj=model.seq_map_key_proj,
        config=cfg.to_dict(),
        val_metrics={},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)


def _write_generator_ckpt(path: Path) -> None:
    cfg = GeneratorPretrainConfig(generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24))
    model = SiteConditionedGeneratorModel(cfg.generator)
    payload = {
        "epoch": 0,
        "generator_state_dict": model.state_dict(),
        "config": cfg.to_dict(),
        "val_metrics": {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


class _FakeMatcherModel:
    def encode_protein(self, _batch):
        return torch.zeros((1, 256), dtype=torch.float32)


class _FakeMatcher:
    def __init__(self):
        self.model = _FakeMatcherModel()

    def _prepare_protein(self, site_graph):
        return site_graph

    def predict(self, site_graph, sequences, batch_size=128):
        rows = []
        for seq in sequences:
            rows.append(
                {
                    "sequence": seq,
                    "compatibility_score": float(seq.count("G")) + 0.1 * float(len(seq)),
                    "kd_proxy": float(len(seq)),
                }
            )
        return rows


class _FakePredictor(_FakeMatcher):
    def __init__(self, checkpoint_path=None, device="cpu"):
        super().__init__()
        self.device = torch.device("cpu")


class _SpecificityAwareFakePredictor(_FakeMatcher):
    def __init__(self, checkpoint_path=None, device="cpu"):
        super().__init__()
        self.device = torch.device("cpu")

    def predict(self, site_graph, sequences, batch_size=128):
        site_tag = str(site_graph.get("tag", "target"))
        rows = []
        for seq in sequences:
            compat = float(seq.count("G"))
            if site_tag.startswith("off") or "other_aptamer" in site_tag:
                compat = compat + (2.5 if "GG" in seq else 0.0)
            rows.append(
                {
                    "sequence": seq,
                    "compatibility_score": compat,
                    "kd_proxy": float(len(seq)),
                }
            )
        return rows


class GeneratorIntegrationTests(unittest.TestCase):
    def test_length_sweep_targets_prioritizes_protein_only_range_without_seed(self):
        targets = _length_sweep_targets(15, 45, step=5)
        self.assertEqual(targets[:4], [30, 35, 40, 45])
        self.assertIn(15, targets)
        self.assertIn(20, targets)
        self.assertIn(25, targets)

    def test_single_site_ranking_can_penalize_poor_developability(self):
        predictor = _FakePredictor()
        target_site = {"dna_chain_id": "A", "graph": {"tag": "target"}}
        candidates = ["GGGGGGGGGG", "AGGGAGGGAG"]

        class _DevelopabilityFlipPredictor(_FakePredictor):
            def predict(self, site_graph, sequences, batch_size=128):
                rows = []
                for seq in sequences:
                    compat = 5.0 if seq == "GGGGGGGGGG" else 4.95
                    rows.append(
                        {
                            "sequence": seq,
                            "compatibility_score": compat,
                            "kd_proxy": 1.0,
                        }
                    )
                return rows

        df = _rank_single_site_candidates(
            predictor=_DevelopabilityFlipPredictor(),
            target_site=target_site,
            off_target_sites=[],
            candidates=candidates,
            candidate_batch_size=16,
            developability_weight=0.5,
            gc_soft_min=0.35,
            gc_soft_max=0.75,
            max_homopolymer=5,
        )
        self.assertEqual(str(df.iloc[0]["sequence"]), "AGGGAGGGAG")
        self.assertGreater(float(df.iloc[0]["final_ranking_score"]), float(df.iloc[1]["final_ranking_score"]))

    def test_single_site_ranking_defaults_to_raw_scorer_order(self):
        class _RawScorePredictor(_FakePredictor):
            def predict(self, site_graph, sequences, batch_size=128):
                rows = []
                for seq in sequences:
                    compat = 5.0 if seq == "GGGGGGGGGG" else 4.95
                    rows.append(
                        {
                            "sequence": seq,
                            "compatibility_score": compat,
                            "kd_proxy": 1.0,
                        }
                    )
                return rows

        df = _rank_single_site_candidates(
            predictor=_RawScorePredictor(),
            target_site={"dna_chain_id": "A", "graph": {"tag": "target"}},
            off_target_sites=[],
            candidates=["GGGGGGGGGG", "AGGGAGGGAG"],
            candidate_batch_size=16,
        )
        self.assertEqual(str(df.iloc[0]["sequence"]), "GGGGGGGGGG")
        self.assertNotIn("final_ranking_score", df.columns)

    def test_lm_trainer_tiny_run(self):
        with _workspace_tempdir() as root:
            pretrain_meta = root / "pretrain_meta.parquet"
            finetune_meta = root / "finetune_meta.parquet"
            pd.DataFrame(
                {
                    "dna_sequence": [
                        "ACGTACGTACGTACG",
                        "GGGGTTGGGGTTGGG",
                        "TTTTGGTTTTGGTTT",
                        "ACACACACACACACA",
                        "CGCGCGCGCGCGCGC",
                        "GATTACAGATTACAG",
                    ],
                }
            ).to_parquet(pretrain_meta)
            pd.DataFrame(
                {
                    "aptamer_sequence_model": [
                        "GGTTGGTTGGTTGGT",
                        "CCCAAACCCAAACCC",
                        "ATATATATATATATA",
                        "GCGCTAGCGCTAGCG",
                    ],
                }
            ).to_parquet(finetune_meta)

            cfg = GeneratorPretrainConfig(
                pretrain_metadata_path=str(pretrain_meta),
                finetune_metadata_path=str(finetune_meta),
                output_dir=str(root / "lm_out"),
                epochs=1,
                batch_size=2,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                validation_num_generate=4,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24),
            )
            trainer = DNALanguageModelTrainer(cfg, device="cpu")
            trainer.run()

            self.assertTrue((root / "lm_out" / "latest.pt").exists())
            self.assertTrue((root / "lm_out" / "best.pt").exists())
            self.assertTrue((root / "lm_out" / "history.json").exists())
            self.assertTrue((root / "lm_out" / "best_metrics.json").exists())

    def test_conditional_trainer_tiny_run(self):
        with _workspace_tempdir() as root:
            feature_dir = root / "feature_dir"
            graphs_dir = feature_dir / "graphs"
            graphs_dir.mkdir(parents=True, exist_ok=True)

            rows = []
            seqs = ["GGTTGG", "CCCAAA", "ATATAT", "GCGCTA"]
            for i, seq in enumerate(seqs):
                graph_path = graphs_dir / f"sample_{i}.pt"
                torch.save(_make_graph(), graph_path)
                rows.append(
                    {
                        "record_id": f"REC_{i}",
                        "sample_id": f"SAMPLE_{i}",
                        "parent_record_id": f"REC_{i}",
                        "split_group": f"GROUP_{i}",
                        "graph_path": str(graph_path),
                        "aptamer_sequence_model": f"{seq}{seq}{seq}"[:15],
                        "kd_nm": float(i + 1),
                    }
                )
            meta_path = feature_dir / "metadata.parquet"
            pd.DataFrame(rows).to_parquet(meta_path)

            dual_ckpt = root / "dual_tower.pt"
            _write_dual_tower_ckpt(dual_ckpt)

            cfg = GeneratorFinetuneConfig(
                site_encoder_ckpt=str(dual_ckpt),
                feature_dir=str(feature_dir),
                metadata_path=str(meta_path),
                output_dir=str(root / "cond_out"),
                epochs=1,
                batch_size=2,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                validation_num_generate=4,
                validation_max_sites=2,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24),
            )
            trainer = ConditionalGeneratorTrainer(cfg, device="cpu")
            trainer.run()

            self.assertTrue((root / "cond_out" / "latest.pt").exists())
            self.assertTrue((root / "cond_out" / "best.pt").exists())
            self.assertTrue((root / "cond_out" / "history.json").exists())
            self.assertTrue((root / "cond_out" / "best_metrics.json").exists())

    def test_conditional_validation_reports_specificity_metrics(self):
        with _workspace_tempdir() as root:
            feature_dir = root / "feature_dir"
            graphs_dir = feature_dir / "graphs"
            graphs_dir.mkdir(parents=True, exist_ok=True)

            rows = []
            tagged = [("target", "P1", "REC1", "A", "S1"), ("same_complex_other_aptamer", "P1", "REC1", "B", "S2"), ("off_other_protein", "P2", "REC2", "C", "S1")]
            for i, (tag, protein_id, parent_record_id, dna_chain_id, site_id) in enumerate(tagged):
                graph_path = graphs_dir / f"sample_{i}.pt"
                torch.save({"tag": tag, **_make_graph()}, graph_path)
                rows.append(
                    {
                        "record_id": f"REC_{i}",
                        "parent_record_id": parent_record_id,
                        "sample_id": f"SAMPLE_{i}",
                        "graph_path": str(graph_path),
                        "aptamer_sequence_model": "AGAGAGAGAGAGAGA",
                        "kd_nm": 1.0,
                        "pure_protein_id": protein_id,
                        "dna_chain_id": dna_chain_id,
                        "site_id": site_id,
                    }
                )
            meta_path = feature_dir / "metadata.parquet"
            pd.DataFrame(rows).to_parquet(meta_path)

            dual_ckpt = root / "dual_tower.pt"
            _write_dual_tower_ckpt(dual_ckpt)

            cfg = GeneratorFinetuneConfig(
                site_encoder_ckpt=str(dual_ckpt),
                feature_dir=str(feature_dir),
                metadata_path=str(meta_path),
                include_pretrain_graphs=False,
                output_dir=str(root / "cond_out"),
                epochs=1,
                batch_size=3,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                validation_max_sites=3,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24),
            )
            trainer = ConditionalGeneratorTrainer(cfg, device="cpu")
            trainer.scorer = _SpecificityAwareFakePredictor()
            loader = trainer.build_loader()

            fake_tokens = torch.tensor([[6, 3, 3, 3, 3, 7]] * 3, dtype=torch.long)
            with patch.object(trainer.model, "generate", return_value=fake_tokens):
                metrics = trainer._validation_generation_metrics(loader)

            self.assertIn("scorer_specificity_mean", metrics)
            self.assertIn("scorer_ranking_mean", metrics)
            self.assertIn("scorer_offtarget_compat_mean", metrics)
            self.assertLess(metrics["scorer_specificity_mean"], metrics["scorer_compat_mean"])

    def test_generator_rerank_loop(self):
        with _workspace_tempdir() as root:
            gen_ckpt = root / "generator.pt"
            _write_generator_ckpt(gen_ckpt)
            generator = AptamerGenerator(gen_ckpt, scorer_checkpoint_path=None, device="cpu")
            matcher = _FakeMatcher()
            site_graph = _make_graph()

            with patch.object(generator, "generate_from_site_graph", return_value=["AAAA", "GGGG", "CCGG", "TTTT"]):
                ranked = generator.generate_and_rerank(site_graph, matcher, num_candidates=4, top_k=3)

            self.assertEqual(len(ranked), 3)
            self.assertEqual(ranked[0]["sequence"], "GGGG")
            self.assertGreaterEqual(ranked[0]["compatibility_score"], ranked[1]["compatibility_score"])

    def test_generator_rerank_loop_without_mocked_generation(self):
        with _workspace_tempdir() as root:
            gen_ckpt = root / "generator.pt"
            _write_generator_ckpt(gen_ckpt)
            generator = AptamerGenerator(gen_ckpt, scorer_checkpoint_path=None, device="cpu")
            matcher = _FakeMatcher()
            site_graph = _make_graph()

            ranked = generator.generate_and_rerank(site_graph, matcher, num_candidates=4, top_k=2)

            self.assertGreaterEqual(len(ranked), 1)
            self.assertIn("sequence", ranked[0])
            self.assertIn("compatibility_score", ranked[0])

    def test_generator_length_sweep_does_not_require_seed_sequence(self):
        with _workspace_tempdir() as root:
            gen_ckpt = root / "generator.pt"
            _write_generator_ckpt(gen_ckpt)
            generator = AptamerGenerator(gen_ckpt, scorer_checkpoint_path=None, device="cpu")
            matcher = _FakeMatcher()
            site_graph = _make_graph()

            calls = []

            def _fake_generate_diverse(site_emb, num_candidates=100, temperatures=(0.85,), top_ps=(1.0,), top_ks=(0,), site_mask=None, length_bin=None):
                calls.append(int(length_bin) if length_bin is not None else 0)
                return [f"A{int(length_bin or 0)}G"]

            with patch.object(generator, "generate_diverse", side_effect=_fake_generate_diverse):
                out = generator.generate_from_site_graph(
                    site_graph,
                    matcher,
                    num_candidates=6,
                    diverse=True,
                    target_lengths=[20, 30, 40],
                )

            self.assertGreaterEqual(len(calls), 3)
            self.assertEqual(len(out), 3)
            self.assertEqual(len(set(calls)), 3)

    def test_generator_rerank_loop_uses_specificity_margin_when_offtargets_present(self):
        with _workspace_tempdir() as root:
            gen_ckpt = root / "generator.pt"
            _write_generator_ckpt(gen_ckpt)
            generator = AptamerGenerator(gen_ckpt, scorer_checkpoint_path=None, device="cpu")
            matcher = _SpecificityAwareFakePredictor()
            site_graph = {"tag": "target", **_make_graph()}
            off_target = {"tag": "off_1", **_make_graph()}

            with patch.object(generator, "generate_from_site_graph", return_value=["GGGG", "AGAG", "AAAA"]):
                ranked = generator.generate_and_rerank(
                    site_graph,
                    matcher,
                    num_candidates=3,
                    top_k=3,
                    off_target_graphs=[off_target],
                )

            self.assertEqual(ranked[0]["sequence"], "AGAG")
            self.assertIn("specificity_margin", ranked[0])
            self.assertIn("offtarget_max_compatibility", ranked[0])

    def test_build_dpo_preferences_tiny(self):
        with _workspace_tempdir() as root:
            feature_dir = root / "feature_dir"
            graphs_dir = feature_dir / "graphs"
            graphs_dir.mkdir(parents=True, exist_ok=True)

            rows = []
            for i in range(2):
                graph_path = graphs_dir / f"sample_{i}.pt"
                torch.save(_make_graph(), graph_path)
                rows.append(
                    {
                        "record_id": f"REC_{i}",
                        "sample_id": f"SAMPLE_{i}",
                        "graph_path": str(graph_path),
                        "aptamer_sequence_model": "GGTTGGTTGGTTGGT",
                        "kd_nm": 1.0,
                    }
                )
            pd.DataFrame(rows).to_parquet(feature_dir / "metadata.parquet")

            dual_ckpt = root / "dual_tower.pt"
            gen_ckpt = root / "generator.pt"
            _write_dual_tower_ckpt(dual_ckpt)
            _write_generator_ckpt(gen_ckpt)

            cfg = DPOConfig(
                generator_ckpt=str(gen_ckpt),
                scorer_ckpt=str(dual_ckpt),
                feature_dir=str(feature_dir),
                num_candidates=4,
                top_fraction=0.25,
                bottom_fraction=0.25,
                max_sites_per_build=1,
                min_candidate_length=4,
                max_candidate_length=12,
                use_amp=False,
                disable_tqdm=True,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24),
            )

            with patch("scripts.modeling.training.generator_trainer.AptamerPredictor", _FakePredictor):
                with patch.object(AptamerGenerator, "generate_from_site_graph", return_value=["AAAA", "GGGG", "CCGG", "TTTT"]):
                    pref = build_dpo_preference_dataframe(cfg, device="cpu")

            self.assertGreaterEqual(len(pref), 1)
            self.assertIn("winner_seq", pref.columns)
            self.assertIn("loser_seq", pref.columns)
            self.assertIn("site_emb", pref.columns)

    def test_build_dpo_preferences_uses_specificity_reward_when_offtargets_present(self):
        with _workspace_tempdir() as root:
            feature_dir = root / "feature_dir"
            graphs_dir = feature_dir / "graphs"
            negatives_dir = feature_dir / "negatives"
            graphs_dir.mkdir(parents=True, exist_ok=True)
            negatives_dir.mkdir(parents=True, exist_ok=True)

            target_path = graphs_dir / "target.pt"
            other_path = graphs_dir / "other.pt"
            neg_path = graphs_dir / "neg.pt"
            neg_pair_dir = feature_dir / "negatives"
            neg_pair_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"tag": "target", **_make_graph()}, target_path)
            torch.save({"tag": "same_complex_other_aptamer", **_make_graph()}, other_path)
            torch.save({"tag": "off_ads", **_make_graph()}, neg_path)

            pd.DataFrame(
                [
                    {
                        "record_id": "REC_0",
                        "parent_record_id": "REC_PARENT",
                        "sample_id": "SAMPLE_TARGET",
                        "graph_path": str(target_path),
                        "aptamer_sequence_model": "GGTTGGTTGGTTGGT",
                        "kd_nm": 1.0,
                        "pure_protein_id": "P1",
                        "dna_chain_id": "A",
                        "site_id": "S1",
                    },
                    {
                        "record_id": "REC_1",
                        "parent_record_id": "REC_PARENT",
                        "sample_id": "SAMPLE_OTHER",
                        "graph_path": str(other_path),
                        "aptamer_sequence_model": "AACCAACCAACCAAC",
                        "kd_nm": 1.0,
                        "pure_protein_id": "P1",
                        "dna_chain_id": "B",
                        "site_id": "S2",
                    },
                ]
            ).to_parquet(feature_dir / "metadata.parquet")
            pd.DataFrame(
                [
                    {
                        "sample_id": "NEG_1",
                        "graph_path": str(neg_path),
                        "pure_protein_id": "P1",
                    }
                ]
            ).to_parquet(negatives_dir / "negative_samples.parquet")
            pd.DataFrame(
                [
                    {
                        "anchor_sample_id": "SAMPLE_TARGET",
                        "negative_sample_id": "NEG_1",
                        "hard_negative_type": "adsorption_surface",
                    }
                ]
            ).to_parquet(neg_pair_dir / "hard_negative_pairs.parquet")

            dual_ckpt = root / "dual_tower.pt"
            gen_ckpt = root / "generator.pt"
            _write_dual_tower_ckpt(dual_ckpt)
            _write_generator_ckpt(gen_ckpt)

            cfg = DPOConfig(
                generator_ckpt=str(gen_ckpt),
                scorer_ckpt=str(dual_ckpt),
                feature_dir=str(feature_dir),
                num_candidates=3,
                top_fraction=0.34,
                bottom_fraction=0.34,
                max_sites_per_build=1,
                min_candidate_length=4,
                max_candidate_length=12,
                use_amp=False,
                disable_tqdm=True,
                reward_mode="scorer_specificity",
                specificity_max_offtargets=4,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24),
            )

            with patch("scripts.modeling.training.generator_trainer.AptamerPredictor", _SpecificityAwareFakePredictor):
                with patch.object(AptamerGenerator, "generate_from_site_graph", return_value=["GGGG", "AGAG", "AAAA"]):
                    pref = build_dpo_preference_dataframe(cfg, device="cpu")

            self.assertGreaterEqual(len(pref), 1)
            self.assertIn("winner_specificity_margin", pref.columns)
            self.assertEqual(pref.iloc[0]["winner_seq"], "AGAG")

    def test_dpo_trainer_tiny_run(self):
        with _workspace_tempdir() as root:
            out_dir = root / "dpo_out"
            gen_ckpt = root / "generator.pt"
            _write_generator_ckpt(gen_ckpt)
            pref = pd.DataFrame(
                [
                    {
                        "site_emb": [0.0] * 256,
                        "winner_seq": "GGGGTTGGGGTTGGG",
                        "loser_seq": "AAAAAAAAAAAAAAA",
                    },
                    {
                        "site_emb": [0.1] * 256,
                        "winner_seq": "CCCGGGCCCGGGCCC",
                        "loser_seq": "TTTTTTTTTTTTTTT",
                    },
                    {
                        "site_emb": [0.2] * 256,
                        "winner_seq": "GCGCGCGCGCGCGCG",
                        "loser_seq": "ATATATATATATATA",
                    },
                    {
                        "site_emb": [0.3] * 256,
                        "winner_seq": "GGTTGGTTGGTTGGT",
                        "loser_seq": "AACCAAAACCAAAAC",
                    },
                ]
            )
            pref["sample_id"] = [f"site_{i}" for i in range(len(pref))]
            cfg = DPOConfig(
                generator_ckpt=str(gen_ckpt),
                init_ckpt=str(gen_ckpt),
                output_dir=str(out_dir),
                epochs=1,
                batch_size=2,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                validation_num_generate=4,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24),
            )
            trainer = DPOTrainer(cfg, device="cpu")
            self.assertIsNotNone(trainer.reference_model)
            trainer.run(pref)

            self.assertTrue((out_dir / "latest.pt").exists())
            self.assertTrue((out_dir / "best.pt").exists())
            self.assertTrue((out_dir / "history.json").exists())
            self.assertTrue((out_dir / "best_metrics.json").exists())

    def test_dpo_soft_labels_change_loss(self):
        """Soft label weighting should produce a different loss than hard labels."""
        with _workspace_tempdir() as root:
            gen_ckpt = root / "generator.pt"
            _write_generator_ckpt(gen_ckpt)
            pref = pd.DataFrame(
                [
                    {
                        "site_emb": [0.0] * 256,
                        "winner_seq": "GGGGTTGGGGTTGGG",
                        "loser_seq": "AAAAAAAAAAAAAAA",
                        "winner_reward": 5.0,
                        "loser_reward": 1.0,
                    },
                    {
                        "site_emb": [0.1] * 256,
                        "winner_seq": "CCCGGGCCCGGGCCC",
                        "loser_seq": "TTTTTTTTTTTTTTT",
                        "winner_reward": 5.0,
                        "loser_reward": 4.9,
                    },
                ]
            )
            gen_cfg = GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24)

            cfg_hard = DPOConfig(
                generator_ckpt=str(gen_ckpt), init_ckpt=str(gen_ckpt),
                output_dir=str(root / "dpo_hard"), epochs=1, batch_size=2,
                num_workers=0, use_amp=False, disable_tqdm=True,
                use_soft_labels=False, generator=gen_cfg,
            )
            cfg_soft = DPOConfig(
                generator_ckpt=str(gen_ckpt), init_ckpt=str(gen_ckpt),
                output_dir=str(root / "dpo_soft"), epochs=1, batch_size=2,
                num_workers=0, use_amp=False, disable_tqdm=True,
                use_soft_labels=True, generator=gen_cfg,
            )
            trainer_hard = DPOTrainer(cfg_hard, device="cpu")
            trainer_soft = DPOTrainer(cfg_soft, device="cpu")
            # Share weights for fair comparison
            trainer_soft.model.load_state_dict(trainer_hard.model.state_dict())
            trainer_soft.reference_model.load_state_dict(trainer_hard.reference_model.state_dict())

            from scripts.modeling.data.generator_data import DPOPreferenceDataset, collate_generator_dpo
            ds = DPOPreferenceDataset(pref)
            batch = collate_generator_dpo([ds[0], ds[1]])

            loss_hard, _ = trainer_hard.training_step(batch)
            loss_soft, _ = trainer_soft.training_step(batch)
            self.assertTrue(torch.isfinite(loss_hard).item())
            self.assertTrue(torch.isfinite(loss_soft).item())
            self.assertNotAlmostEqual(float(loss_hard.detach()), float(loss_soft.detach()), places=5)

    def test_dpo_kl_reg_increases_loss(self):
        """KL regularisation should add a non-negative penalty to the loss."""
        with _workspace_tempdir() as root:
            gen_ckpt = root / "generator.pt"
            _write_generator_ckpt(gen_ckpt)
            pref = pd.DataFrame(
                [
                    {
                        "site_emb": [0.0] * 256,
                        "winner_seq": "GGGGTTGGGGTTGGG",
                        "loser_seq": "AAAAAAAAAAAAAAA",
                        "winner_reward": 5.0,
                        "loser_reward": 1.0,
                    },
                ]
            )
            gen_cfg = GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24)

            cfg_base = DPOConfig(
                generator_ckpt=str(gen_ckpt), init_ckpt=str(gen_ckpt),
                output_dir=str(root / "dpo_base"), epochs=1, batch_size=1,
                num_workers=0, use_amp=False, disable_tqdm=True,
                lambda_kl_reg=0.0, generator=gen_cfg,
            )
            cfg_kl = DPOConfig(
                generator_ckpt=str(gen_ckpt), init_ckpt=str(gen_ckpt),
                output_dir=str(root / "dpo_kl"), epochs=1, batch_size=1,
                num_workers=0, use_amp=False, disable_tqdm=True,
                lambda_kl_reg=1.0, generator=gen_cfg,
            )
            trainer_base = DPOTrainer(cfg_base, device="cpu")
            trainer_kl = DPOTrainer(cfg_kl, device="cpu")
            # Diverge policy from reference so KL > 0
            for p in trainer_kl.model.parameters():
                p.data.add_(torch.randn_like(p) * 0.1)
            trainer_base.model.load_state_dict(trainer_kl.model.state_dict())

            from scripts.modeling.data.generator_data import DPOPreferenceDataset, collate_generator_dpo
            ds = DPOPreferenceDataset(pref)
            batch = collate_generator_dpo([ds[0]])

            loss_base, diag_base = trainer_base.training_step(batch)
            loss_kl, diag_kl = trainer_kl.training_step(batch)
            self.assertTrue(torch.isfinite(loss_base).item())
            self.assertTrue(torch.isfinite(loss_kl).item())
            self.assertGreater(float(loss_kl.detach()), float(loss_base.detach()))
            self.assertGreater(diag_kl["kl_div"], 0.0)

    def test_dpo_data_filtering_removes_noisy_pairs(self):
        """Percentile-based data filtering should remove small-gap pairs."""
        with _workspace_tempdir() as root:
            gen_ckpt = root / "generator.pt"
            _write_generator_ckpt(gen_ckpt)
            pref = pd.DataFrame(
                [
                    {"site_emb": [0.0] * 256, "winner_seq": "GGGGTTGGGGTTGGG", "loser_seq": "AAAAAAAAAAAAAAA", "winner_reward": 5.0, "loser_reward": 1.0},
                    {"site_emb": [0.1] * 256, "winner_seq": "CCCGGGCCCGGGCCC", "loser_seq": "TTTTTTTTTTTTTTT", "winner_reward": 5.0, "loser_reward": 4.99},
                    {"site_emb": [0.2] * 256, "winner_seq": "GCGCGCGCGCGCGCG", "loser_seq": "ATATATATATATATA", "winner_reward": 5.0, "loser_reward": 4.98},
                    {"site_emb": [0.3] * 256, "winner_seq": "GGTTGGTTGGTTGGT", "loser_seq": "AACCAAAACCAAAAC", "winner_reward": 5.0, "loser_reward": 2.0},
                    {"site_emb": [0.4] * 256, "winner_seq": "GGAATTGGAATTGGA", "loser_seq": "CCTTAACCTTAACC", "winner_reward": 5.0, "loser_reward": 3.0},
                ]
            )
            gen_cfg = GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24)
            cfg = DPOConfig(
                generator_ckpt=str(gen_ckpt), init_ckpt=str(gen_ckpt),
                output_dir=str(root / "dpo_filter"), epochs=1, batch_size=2,
                num_workers=0, use_amp=False, disable_tqdm=True,
                min_reward_gap_percentile=40.0,  # drop bottom 40% by gap
                generator=gen_cfg,
            )
            trainer = DPOTrainer(cfg, device="cpu")
            filtered = trainer._filter_preference_data(pref)
            # The two tiny-gap pairs (gap=0.01, 0.02) should be filtered out
            self.assertLess(len(filtered), len(pref))
            # All surviving pairs should have gap >= the 40th percentile threshold
            gaps = (filtered["winner_reward"] - filtered["loser_reward"]).abs()
            self.assertTrue((gaps >= 0.02).all())

    def test_dpo_frozen_init_requires_matching_ckpts(self):
        with _workspace_tempdir() as root:
            gen_ckpt_a = root / "generator_a.pt"
            gen_ckpt_b = root / "generator_b.pt"
            _write_generator_ckpt(gen_ckpt_a)
            _write_generator_ckpt(gen_ckpt_b)
            cfg = DPOConfig(
                generator_ckpt=str(gen_ckpt_a),
                init_ckpt=str(gen_ckpt_b),
                output_dir=str(root / "dpo_bad"),
                epochs=1,
                batch_size=2,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24),
            )
            with self.assertRaises(ValueError):
                DPOTrainer(cfg, device="cpu")

    def test_structural_regularization_changes_conditional_training_loss(self):
        with _workspace_tempdir() as root:
            feature_dir = root / "feature_dir"
            graphs_dir = feature_dir / "graphs"
            graphs_dir.mkdir(parents=True, exist_ok=True)

            graph_path = graphs_dir / "sample_0.pt"
            torch.save(_make_graph(), graph_path)
            meta_path = feature_dir / "metadata.parquet"
            pd.DataFrame(
                [
                    {
                        "record_id": "REC_0",
                        "sample_id": "SAMPLE_0",
                        "graph_path": str(graph_path),
                        "aptamer_sequence_model": "GGTTGGTTGGTTGGT",
                        "kd_nm": 1.0,
                    }
                ]
            ).to_parquet(meta_path)

            dual_ckpt = root / "dual_tower.pt"
            _write_dual_tower_ckpt(dual_ckpt)

            cfg_base = GeneratorFinetuneConfig(
                site_encoder_ckpt=str(dual_ckpt),
                feature_dir=str(feature_dir),
                metadata_path=str(meta_path),
                output_dir=str(root / "cond_base"),
                epochs=1,
                batch_size=1,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                lambda_struct_reg=0.0,
                lambda_rdrop=0.0,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24, dropout=0.0),
            )
            cfg_reg = GeneratorFinetuneConfig(
                site_encoder_ckpt=str(dual_ckpt),
                feature_dir=str(feature_dir),
                metadata_path=str(meta_path),
                output_dir=str(root / "cond_reg"),
                epochs=1,
                batch_size=1,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                lambda_struct_reg=0.5,
                lambda_rdrop=0.0,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24, dropout=0.0),
            )
            trainer_base = ConditionalGeneratorTrainer(cfg_base, device="cpu")
            trainer_reg = ConditionalGeneratorTrainer(cfg_reg, device="cpu")
            trainer_reg.model.load_state_dict(trainer_base.model.state_dict())

            ds = ConditionalGeneratorDataset(str(meta_path), seed=42)
            batch = collate_generator_conditional([ds[0]])

            loss_base = trainer_base.training_step(batch)
            with patch("scripts.modeling.training.generator_trainer.structural_regularization_loss", return_value=torch.tensor(1.0)):
                loss_reg = trainer_reg.training_step(batch)

            self.assertTrue(torch.isfinite(loss_base).item())
            self.assertTrue(torch.isfinite(loss_reg).item())
            self.assertGreater(float(loss_reg.detach()), float(loss_base.detach()))

    def test_specificity_regularization_changes_conditional_training_loss(self):
        with _workspace_tempdir() as root:
            feature_dir = root / "feature_dir"
            graphs_dir = feature_dir / "graphs"
            graphs_dir.mkdir(parents=True, exist_ok=True)

            rows = []
            tagged = [("target", "P1", "REC1", "A", "S1"), ("same_complex_other_aptamer", "P1", "REC1", "B", "S2")]
            for i, (tag, protein_id, parent_record_id, dna_chain_id, site_id) in enumerate(tagged):
                graph_path = graphs_dir / f"sample_{i}.pt"
                torch.save({"tag": tag, **_make_graph()}, graph_path)
                rows.append(
                    {
                        "record_id": f"REC_{i}",
                        "parent_record_id": parent_record_id,
                        "sample_id": f"SAMPLE_{i}",
                        "graph_path": str(graph_path),
                        "aptamer_sequence_model": "AGAGAGAGAGAGAGA",
                        "kd_nm": 1.0,
                        "pure_protein_id": protein_id,
                        "dna_chain_id": dna_chain_id,
                        "site_id": site_id,
                    }
                )
            meta_path = feature_dir / "metadata.parquet"
            pd.DataFrame(rows).to_parquet(meta_path)

            dual_ckpt = root / "dual_tower.pt"
            _write_dual_tower_ckpt(dual_ckpt)

            cfg_base = GeneratorFinetuneConfig(
                site_encoder_ckpt=str(dual_ckpt),
                feature_dir=str(feature_dir),
                metadata_path=str(meta_path),
                output_dir=str(root / "cond_base"),
                epochs=1,
                batch_size=2,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                lambda_struct_reg=0.0,
                lambda_rdrop=0.0,
                lambda_specificity_reg=0.0,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24, dropout=0.0),
            )
            cfg_reg = GeneratorFinetuneConfig(
                site_encoder_ckpt=str(dual_ckpt),
                feature_dir=str(feature_dir),
                metadata_path=str(meta_path),
                output_dir=str(root / "cond_reg"),
                epochs=1,
                batch_size=2,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                lambda_struct_reg=0.0,
                lambda_rdrop=0.0,
                lambda_specificity_reg=1.0,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24, dropout=0.0),
            )
            trainer_base = ConditionalGeneratorTrainer(cfg_base, device="cpu")
            trainer_reg = ConditionalGeneratorTrainer(cfg_reg, device="cpu")
            trainer_reg.scorer = _SpecificityAwareFakePredictor()

            ds = ConditionalGeneratorDataset(str(meta_path), seed=42)
            batch = collate_generator_conditional([ds[0], ds[1]])

            seq_len = batch["input_tokens"].shape[1]
            vocab = cfg_base.generator.vocab_size
            fake_logits = torch.full((2, seq_len, vocab), -10.0, dtype=torch.float32)
            fake_logits[..., cfg_base.generator.g_token_id] = 10.0

            with patch.object(trainer_base.model, "forward", return_value=fake_logits):
                with torch.no_grad():
                    loss_base = trainer_base.training_step(batch)
            with patch.object(trainer_reg.model, "forward", return_value=fake_logits):
                with torch.no_grad():
                    loss_reg = trainer_reg.training_step(batch)

            self.assertTrue(torch.isfinite(loss_base).item())
            self.assertTrue(torch.isfinite(loss_reg).item())
            self.assertGreater(float(loss_reg.detach()), float(loss_base.detach()))

    def test_conditional_validation_generation_uses_multi_token_site_encoder(self):
        with _workspace_tempdir() as root:
            feature_dir = root / "feature_dir"
            graphs_dir = feature_dir / "graphs"
            graphs_dir.mkdir(parents=True, exist_ok=True)

            rows = []
            for i in range(2):
                graph_path = graphs_dir / f"sample_{i}.pt"
                torch.save(_make_graph(), graph_path)
                rows.append(
                    {
                        "record_id": f"REC_{i}",
                        "sample_id": f"SAMPLE_{i}",
                        "graph_path": str(graph_path),
                        "aptamer_sequence_model": "GGTTGGTTGGTTGGT",
                        "kd_nm": 1.0,
                    }
                )
            meta_path = feature_dir / "metadata.parquet"
            pd.DataFrame(rows).to_parquet(meta_path)

            dual_ckpt = root / "dual_tower.pt"
            _write_dual_tower_ckpt(dual_ckpt)

            cfg = GeneratorFinetuneConfig(
                site_encoder_ckpt=str(dual_ckpt),
                feature_dir=str(feature_dir),
                metadata_path=str(meta_path),
                output_dir=str(root / "cond_val"),
                epochs=1,
                batch_size=2,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                validation_num_generate=2,
                validation_max_sites=2,
                generator=GeneratorConfig(
                    embed_dim=32,
                    hidden_dim=64,
                    num_layers=2,
                    num_heads=4,
                    dim_feedforward=96,
                    max_seq_len=24,
                    use_multi_token_site=True,
                ),
            )
            trainer = ConditionalGeneratorTrainer(cfg, device="cpu")

            ds = ConditionalGeneratorDataset(str(meta_path), seed=42)
            loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0, collate_fn=collate_generator_conditional)

            called = {"encode_dense": 0}
            orig_encode_dense = trainer.site_encoder.encode_dense

            def _wrapped_encode_dense(*args, **kwargs):
                called["encode_dense"] += 1
                return orig_encode_dense(*args, **kwargs)

            trainer.site_encoder.encode_dense = _wrapped_encode_dense
            metrics = trainer._validation_generation_metrics(loader)

            self.assertGreater(called["encode_dense"], 0)
            self.assertIn("seq_validity", metrics)

    def test_build_conditional_generator_metadata_merges_pretrain_and_finetune_and_excludes_blind(self):
        with _workspace_tempdir() as root:
            pre_dir = root / "pretrain"
            pre_graphs = pre_dir / "graphs"
            pre_graphs.mkdir(parents=True, exist_ok=True)
            fin_dir = root / "finetune"
            fin_graphs = fin_dir / "graphs"
            fin_graphs.mkdir(parents=True, exist_ok=True)

            torch.save(_make_graph(), pre_graphs / "PRE_OK.pt")
            torch.save(_make_graph(), pre_graphs / "PRE_BLIND.pt")
            torch.save(_make_graph(), fin_graphs / "FIN_OK.pt")

            pd.DataFrame(
                [
                    {"sample_id": "PRE_OK", "dna_sequence": "ACGTACGTACGTACG", "is_blind_hotspot": 0},
                    {"sample_id": "PRE_BLIND", "dna_sequence": "TTTTTTTTTTTTTTT", "is_blind_hotspot": 1},
                ]
            ).to_parquet(pre_dir / "metadata.parquet")
            pd.DataFrame(
                [
                    {
                        "record_id": "REC_FIN",
                        "sample_id": "FIN_OK",
                        "graph_path": str(fin_graphs / "FIN_OK.pt"),
                        "aptamer_sequence_model": "GGTTGGTTGGTTGGT",
                        "is_blind_hotspot": 0,
                    }
                ]
            ).to_parquet(fin_dir / "metadata.parquet")

            cfg = GeneratorFinetuneConfig(
                site_encoder_ckpt=str(root / "unused.pt"),
                pretrain_feature_dir=str(pre_dir),
                feature_dir=str(fin_dir),
                include_pretrain_graphs=True,
                exclude_blind_hotspots=True,
                pretrain_source_weight=0.25,
                finetune_source_weight=1.0,
            )
            merged = _build_conditional_generator_metadata(cfg)
            self.assertEqual(set(merged["source"].astype(str)), {"pretrain", "finetune"})
            self.assertIn("PRE_OK", set(merged["sample_id"].astype(str)))
            self.assertNotIn("PRE_BLIND", set(merged["sample_id"].astype(str)))
            pre_row = merged[merged["sample_id"].astype(str).eq("PRE_OK")].iloc[0]
            fin_row = merged[merged["sample_id"].astype(str).eq("FIN_OK")].iloc[0]
            self.assertEqual(float(pre_row["source_weight"]), 0.25)
            self.assertEqual(float(fin_row["source_weight"]), 1.0)

    def test_init_ckpt_and_resume_lifecycle(self):
        with _workspace_tempdir() as root:
            pretrain_meta = root / "pretrain_meta.parquet"
            finetune_meta = root / "finetune_meta.parquet"
            pd.DataFrame(
                {
                    "dna_sequence": [
                        "ACGTACGTACGTACG",
                        "GGGGTTGGGGTTGGG",
                        "TTTTGGTTTTGGTTT",
                        "ACACACACACACACA",
                    ]
                }
            ).to_parquet(pretrain_meta)
            pd.DataFrame(
                {
                    "aptamer_sequence_model": [
                        "GGTTGGTTGGTTGGT",
                        "CCCAAACCCAAACCC",
                    ]
                }
            ).to_parquet(finetune_meta)

            base_cfg = GeneratorPretrainConfig(
                pretrain_metadata_path=str(pretrain_meta),
                finetune_metadata_path=str(finetune_meta),
                output_dir=str(root / "lm_base"),
                epochs=1,
                batch_size=2,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                validation_num_generate=2,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24),
            )
            base_trainer = DNALanguageModelTrainer(base_cfg, device="cpu")
            base_trainer.run()
            self.assertTrue((root / "lm_base" / "best.pt").exists())

            init_cfg = GeneratorPretrainConfig(
                pretrain_metadata_path=str(pretrain_meta),
                finetune_metadata_path=str(finetune_meta),
                output_dir=str(root / "lm_init"),
                init_ckpt=str(root / "lm_base" / "best.pt"),
                epochs=1,
                batch_size=2,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                validation_num_generate=2,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24),
            )
            init_trainer = DNALanguageModelTrainer(init_cfg, device="cpu")
            init_trainer.run()
            self.assertTrue((root / "lm_init" / "latest.pt").exists())

            resume_cfg = GeneratorPretrainConfig(
                pretrain_metadata_path=str(pretrain_meta),
                finetune_metadata_path=str(finetune_meta),
                output_dir=str(root / "lm_init"),
                resume=True,
                epochs=2,
                batch_size=2,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                validation_num_generate=2,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24),
            )
            resume_trainer = DNALanguageModelTrainer(resume_cfg, device="cpu")
            resume_trainer.run()
            latest = torch.load(root / "lm_init" / "latest.pt", map_location="cpu", weights_only=False)
            self.assertGreaterEqual(int(latest["epoch"]), 2)

    def test_symmetric_rdrop_is_finite(self):
        helper = _BaseGeneratorTrainer(device="cpu")
        logits_a = torch.randn(2, 4, 8)
        logits_b = torch.randn(2, 4, 8)
        pad_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
        loss = helper._symmetric_rdrop_kl(logits_a, logits_b, pad_mask=pad_mask)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreaterEqual(float(loss), 0.0)

    def test_optimizer_step_recovers_after_nonfinite_gradients(self):
        with _workspace_tempdir() as root:
            pretrain_meta = root / "pretrain_meta.parquet"
            finetune_meta = root / "finetune_meta.parquet"
            pd.DataFrame({"dna_sequence": ["ACGTACGTACGTACG", "GGGGTTGGGGTTGGG"]}).to_parquet(pretrain_meta)
            pd.DataFrame({"aptamer_sequence_model": ["GGTTGGTTGGTTGGT"]}).to_parquet(finetune_meta)

            cfg = GeneratorPretrainConfig(
                pretrain_metadata_path=str(pretrain_meta),
                finetune_metadata_path=str(finetune_meta),
                output_dir=str(root / "lm_amp_guard"),
                epochs=1,
                batch_size=1,
                num_workers=0,
                use_amp=False,
                disable_tqdm=True,
                generator=GeneratorConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, dim_feedforward=96, max_seq_len=24),
            )
            trainer = DNALanguageModelTrainer(cfg, device="cpu")

            trainer.optim.zero_grad(set_to_none=True)
            param = next(trainer.model.parameters())
            param.grad = torch.full_like(param, float("inf"))
            norm = trainer._optimizer_step()
            self.assertFalse(torch.isfinite(torch.tensor(norm)).item())

            trainer.optim.zero_grad(set_to_none=True)
            batch = {
                "input_tokens": torch.tensor([[6, 1, 2, 3]], dtype=torch.long),
                "target_tokens": torch.tensor([[1, 2, 3, 7]], dtype=torch.long),
            }
            loss = trainer._step_loss(batch)
            trainer.scaler.scale(loss).backward()
            norm2 = trainer._optimizer_step()
            self.assertTrue(torch.isfinite(torch.tensor(norm2)).item())


if __name__ == "__main__":
    unittest.main()
