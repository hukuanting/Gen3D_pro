from __future__ import annotations

import unittest

from scripts.xai.sequence_metrics import gc_diff, kmer_jaccard, normalized_edit_similarity
from scripts.xai.visualization.ablation import classify_residue


class SequenceMetricTests(unittest.TestCase):
    def test_normalized_edit_similarity_identity(self):
        self.assertEqual(normalized_edit_similarity("ACGT", "ACGT"), 1.0)

    def test_normalized_edit_similarity_handles_unequal_lengths(self):
        self.assertAlmostEqual(normalized_edit_similarity("ACGT", "ACG"), 0.75)

    def test_kmer_jaccard_and_gc_diff(self):
        self.assertEqual(kmer_jaccard("ACGTAC", "ACGTTC", k=3) > 0.0, True)
        self.assertAlmostEqual(gc_diff("GGCC", "AATT"), 1.0)

    def test_residue_classification(self):
        self.assertEqual(classify_residue("ARG"), "Positively\nCharged")
        self.assertEqual(classify_residue("ASP"), "Negatively\nCharged")
        self.assertEqual(classify_residue("TRP"), "Aromatic")


if __name__ == "__main__":
    unittest.main()
