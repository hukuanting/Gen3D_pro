from __future__ import annotations

import shutil
import unittest
from pathlib import Path

import pandas as pd
import torch

from scripts.modeling.data.schema_validator import validate_finetune_data


class SchemaValidatorTests(unittest.TestCase):
    def test_finetune_validator_audits_split_and_negative_contracts(self):
        test_root = Path("06_inference/outputs/test_tmp")
        test_root.mkdir(parents=True, exist_ok=True)
        root = test_root / "schema_validator_case"
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)

        try:
            graph_a = root / "anchor.pt"
            graph_n = root / "neg.pt"
            torch.save({"x_lock": torch.zeros(2, 3), "pos": torch.zeros(2, 3)}, graph_a)
            torch.save({"x_lock": torch.zeros(2, 3), "pos": torch.zeros(2, 3)}, graph_n)

            metadata = pd.DataFrame(
                [
                    {
                        "sample_id": "A_S1",
                        "parent_record_id": "R1",
                        "branch": "rcsb_real",
                        "graph_path": str(graph_a),
                        "aptamer_sequence_model": "ACGTACGTACGTACG",
                        "has_kd_supervision": 1,
                        "enable_sequence_loss": 1,
                        "structure_loss_weight": 1.0,
                        "has_contrastive_supervision": 1,
                        "split_group": "P1",
                    },
                    {
                        "sample_id": "B_S1",
                        "parent_record_id": "R2",
                        "branch": "rcsb_real",
                        "graph_path": str(graph_a),
                        "aptamer_sequence_model": "TGCATGCATGCATGC",
                        "has_kd_supervision": 1,
                        "enable_sequence_loss": 1,
                        "structure_loss_weight": 1.0,
                        "has_contrastive_supervision": 1,
                        "split_group": "P2",
                    },
                ]
            )
            pairs = pd.DataFrame(
                [
                    {
                        "anchor_sample_id": "A_S1",
                        "negative_sample_id": "NEG_A_S1",
                        "pair_key_sequence": "ACGTACGTACGTACG",
                        "hard_negative_type": "same_pdb_other_dna_site",
                        "anchor_site_id": "S1",
                        "negative_site_id": "S2",
                    }
                ]
            )
            neg = pd.DataFrame(
                [
                    {
                        "sample_id": "NEG_A_S1",
                        "graph_path": str(graph_n),
                    }
                ]
            )

            metadata_path = root / "metadata.parquet"
            pair_path = root / "pairs.parquet"
            neg_path = root / "negative_samples.parquet"
            metadata.to_parquet(metadata_path, index=False)
            pairs.to_parquet(pair_path, index=False)
            neg.to_parquet(neg_path, index=False)

            summary = validate_finetune_data(metadata_path, pair_path, neg_path, raise_on_empty=True)

            self.assertEqual(summary["errors"], 0)
            self.assertEqual(summary["split_group_unique"], 2)
            self.assertEqual(summary["hard_negative_type_counts"]["same_pdb_other_dna_site"], 1)
            self.assertEqual(summary["self_negative_pairs"], 0)
            self.assertEqual(summary["same_site_negative_conflicts"], 0)
        finally:
            if root.exists():
                shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
