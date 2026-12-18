"""Tests for archival evidence bookkeeping, using toy records only."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.validation.audit_thrombin_evidence import (
    archive_stats, fit_sensitivity, norm, unique_index, verify_manifest,
)


class EvidenceTests(unittest.TestCase):
    def test_historical_summary_reconciliation(self):
        head = {"top_sequence": "A", "candidate_mode": "fixture"}
        info = {**head, "deduped_candidate_count": 2}
        verify_manifest(["A", "C"], ["A"], head, info)
        for wrong in ({"top_sequence": "T"}, {"candidate_mode": "wrong"},
                      {"deduped_candidate_count": 3}):
            with self.assertRaises(ValueError):
                verify_manifest(["A", "C"], ["A"], head, {**info, **wrong})

    def test_historical_prefix_and_duplicate_checked(self):
        head = {"top_sequence": "A", "candidate_mode": "fixture"}
        info = {**head, "deduped_candidate_count": 2}
        for rows, short in [(["A","A"], ["A"]), (["A","C"], ["C"]), (["A","C"], [])]:
            with self.assertRaises(ValueError):
                verify_manifest(rows, short, head, info)

    def test_duplicate_labels_fail(self):
        with self.assertRaises(ValueError):
            unique_index([("x", 1), ("x", 2)])

    def test_no_substring_or_wildcard_matching(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "records.csv"
            path.write_text("sequence\nAA\n aA \nAN\nTT\n", encoding="utf-8")
            result = archive_stats({"a": path, "b": path}, {"A", "AC"})
            self.assertEqual(result["distinct_union"], 2)
            self.assertEqual(result["reference_matches"], 0)
            self.assertEqual(result["tables"]["a"]["ambiguous_rows_excluded"], 1)
            self.assertEqual(archive_stats({"a": path}, {"AA"})["reference_matches"], 1)

    def test_invalid_reference_fails(self):
        for value in ("", None, "N", "T A"):
            with self.assertRaises(ValueError):
                norm(value)

    def test_inversion_tie_and_ratio_direction(self):
        result = fit_sensitivity({"a": (1, 4), "b": (2, 3), "c": (3, 4)})
        self.assertEqual(result["total_pairs"], 3)
        self.assertEqual(result["reversed_pairs"], 1)
        self.assertEqual(result["tied_pairs"], 1)
        self.assertEqual(result["median_within_candidate_five_over_three"], 1.5)

    def test_missing_fit_is_not_a_zero(self):
        for value in (float("nan"), float("inf"), 0, -1):
            with self.assertRaises(ValueError):
                fit_sensitivity({"a": (value, 1), "b": (2, 1)})
