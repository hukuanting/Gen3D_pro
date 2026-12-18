from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import shutil

from scripts.modeling.data.generator_data import (
    ConditionalGeneratorDataset,
    DNALanguageModelDataset,
    DPOPreferenceDataset,
    apply_primer_trimming_hook,
    clean_dna_sequence,
    decode_generator_tokens,
    encode_generator_sequence,
    reverse_complement,
)
from scripts.modeling.utils.generator_metrics import compute_sequence_metrics, is_valid_dna_sequence


class GeneratorDataTests(unittest.TestCase):
    def test_clean_and_encode_decode_roundtrip(self):
        seq = "acguNX"
        cleaned = clean_dna_sequence(seq)
        self.assertEqual(cleaned, "ACGTNN")
        tokens = encode_generator_sequence(seq, add_bos=True, add_eos=True)
        decoded = decode_generator_tokens(tokens)
        self.assertEqual(decoded, "ACGTNN")

    def test_reverse_complement(self):
        self.assertEqual(reverse_complement("ACGTN"), "NACGT")

    def test_primer_trimming_hook_is_noop_for_full_view(self):
        seq = "AACCGGTTAACC"
        out = apply_primer_trimming_hook(seq, sequence_view="full", primer_trim_left=3, primer_trim_right=4)
        self.assertEqual(out, clean_dna_sequence(seq))

    def test_primer_trimming_hook_trims_when_non_full_view(self):
        seq = "AACCGGTTAACC"
        out = apply_primer_trimming_hook(seq, sequence_view="trimmed", primer_trim_left=2, primer_trim_right=3)
        self.assertEqual(out, "CCGGTTA")

    def test_conditional_dataset_full_view_disables_crop(self):
        test_root = Path("06_inference/outputs/test_tmp")
        test_root.mkdir(parents=True, exist_ok=True)
        root = test_root / "generator_data_contract_case"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)
        try:
            graph_path = root / "graph.pt"
            torch.save({"x": torch.zeros(2, 3)}, graph_path)
            meta_path = root / "metadata.parquet"
            pd.DataFrame(
                [
                    {
                        "graph_path": str(graph_path),
                        "aptamer_sequence_model": "AACCGGTTAACC",
                        "record_id": "r1",
                        "sample_id": "s1",
                    }
                ]
            ).to_parquet(meta_path, index=False)
            ds = ConditionalGeneratorDataset(
                meta_path,
                sequence_view="full",
                reverse_complement_prob=0.0,
                substitution_prob=0.0,
                random_crop_prob=1.0,
                seed=42,
            )
            item = ds[0]
            self.assertEqual(item["record_id"], "r1")
            self.assertEqual(item["sample_id"], "s1")
            self.assertEqual(item["sequence"], "AACCGGTTAACC")
            self.assertEqual(len(item["input_tokens"]), len("AACCGGTTAACC") + 1)
        finally:
            if root.exists():
                shutil.rmtree(root)

    def test_lm_dataset_crop_respects_min_seq_len(self):
        test_root = Path("06_inference/outputs/test_tmp")
        test_root.mkdir(parents=True, exist_ok=True)
        root = test_root / "generator_lm_crop_case"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)
        try:
            pretrain_path = root / "pretrain_meta.parquet"
            finetune_path = root / "finetune_meta.parquet"
            pd.DataFrame({"dna_sequence": ["A" * 20]}).to_parquet(pretrain_path, index=False)
            pd.DataFrame({"aptamer_sequence_model": ["C" * 20]}).to_parquet(finetune_path, index=False)
            ds = DNALanguageModelDataset(
                pretrain_metadata_path=pretrain_path,
                finetune_metadata_path=finetune_path,
                min_seq_len=15,
                max_seq_len=80,
                random_crop_prob=1.0,
                reverse_complement_prob=0.0,
                substitution_prob=0.0,
                seed=42,
            )
            item = ds[0]
            self.assertGreaterEqual(len(item["sequence"]), 15)
        finally:
            if root.exists():
                shutil.rmtree(root)

    def test_lm_dataset_ingests_raw_sequence_csvs(self):
        test_root = Path("06_inference/outputs/test_tmp")
        test_root.mkdir(parents=True, exist_ok=True)
        root = test_root / "generator_lm_raw_csv_case"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)
        try:
            pretrain_path = root / "pretrain_meta.parquet"
            finetune_path = root / "finetune_meta.parquet"
            raw_csv_path = root / "aptamerbase_like.csv"
            pd.DataFrame({"dna_sequence": []}).to_parquet(pretrain_path, index=False)
            pd.DataFrame({"aptamer_sequence_model": []}).to_parquet(finetune_path, index=False)
            pd.DataFrame({"sequence": ["AUGCAUGCAUGCAUG", "TTTTCCCCAAAAGGGG"]}).to_csv(raw_csv_path, index=False)
            ds = DNALanguageModelDataset(
                pretrain_metadata_path=pretrain_path,
                finetune_metadata_path=finetune_path,
                raw_sequence_csv_paths=[str(raw_csv_path)],
                min_seq_len=15,
                max_seq_len=80,
                seed=42,
            )
            self.assertEqual(len(ds), 2)
            self.assertIn("ATGCATGCATGCATG", ds.sequences)
            self.assertIn("TTTTCCCCAAAAGGGG", ds.sequences)
        finally:
            if root.exists():
                shutil.rmtree(root)

    def test_sequence_metrics(self):
        seqs = ["ACGT", "ACGT", "GGGG", "TTTT"]
        metrics = compute_sequence_metrics(seqs, min_len=4, max_len=8, allow_n=False)
        self.assertAlmostEqual(metrics["seq_validity"], 1.0)
        self.assertAlmostEqual(metrics["seq_unique_frac"], 0.75)
        self.assertGreater(metrics["seq_distinct_1"], 0.0)
        self.assertTrue(is_valid_dna_sequence("ACGT", min_len=4, max_len=8))
        self.assertFalse(is_valid_dna_sequence("ACGX", min_len=4, max_len=8))

    def test_dpo_preference_dataset_handles_object_array_site_emb(self):
        df = pd.DataFrame(
            [
                {
                    "site_emb": [[0.1, 0.2], [0.3, 0.4]],
                    "site_emb_shape": [2, 2],
                    "site_mask": [True, False],
                    "winner_seq": "ACGTACGTACGTACG",
                    "loser_seq": "TTTTTTTTTTTTTTT",
                }
            ]
        )
        ds = DPOPreferenceDataset(df)
        item = ds[0]
        self.assertEqual(tuple(item["site_emb"].shape), (2, 2))
        self.assertEqual(item["site_emb"].dtype, torch.float32)
        self.assertTrue(torch.equal(item["site_mask"], torch.tensor([True, False], dtype=torch.bool)))

    def test_dpo_preference_dataset_handles_nested_object_rows(self):
        site_emb = np.empty((2,), dtype=object)
        site_emb[0] = np.asarray([0.1, 0.2], dtype=np.float32)
        site_emb[1] = np.asarray([0.3, 0.4], dtype=np.float32)
        df = pd.DataFrame(
            [
                {
                    "site_emb": site_emb,
                    "site_emb_shape": [2, 2],
                    "site_mask": [True, True],
                    "winner_seq": "ACGTACGTACGTACG",
                    "loser_seq": "TTTTTTTTTTTTTTT",
                }
            ]
        )
        ds = DPOPreferenceDataset(df)
        item = ds[0]
        self.assertEqual(tuple(item["site_emb"].shape), (2, 2))
        self.assertTrue(torch.allclose(item["site_emb"], torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float32)))


if __name__ == "__main__":
    unittest.main()
