"""Small array checks only: no encoders, downloads, checkpoint or dataset access."""

import unittest

import numpy as np

from retrieval.evaluate import rank_scores
from retrieval.report_evaluation import score_ranked_labels


class ReportEvaluationTests(unittest.TestCase):
    def test_shared_positive_relevance_and_excluded_queries(self):
        labels = np.zeros((4, 14), dtype=int)
        labels[0, 0] = labels[1, 0] = 1
        labels[2, 1] = 1
        labels[3, 13] = 1
        order = np.array([[1, 2, 3, 0], [0, 3, 2, 1], [0, 2, 1, 3], [3, 0, 1, 2]])
        result, queries = score_ranked_labels(labels, order, ks=(1, 2))
        self.assertEqual(result["eligible_positive_queries"], 3)
        self.assertAlmostEqual(result["finding_P@1"], 2 / 3)
        self.assertAlmostEqual(result["finding_P@2"], 0.5)
        self.assertTrue(np.isnan(queries.loc[3, "finding_P@1"]))

    def test_explicit_normal_excludes_blank_uncertain_and_conflicting_positive(self):
        labels = np.zeros((4, 14), dtype=int)
        labels[0, 13] = labels[1, 13] = 1
        labels[1, 0] = 1
        labels[2, 0] = 3
        labels[3, 0] = 2
        order = np.tile(np.arange(4), (4, 1))
        result, _ = score_ranked_labels(labels, order, ks=(1,))
        self.assertEqual(result["eligible_explicit_normal_queries"], 1)
        self.assertEqual(result["explicit_normal_P@5"], 0.25)

    def test_unknown_is_not_explicit_negative_and_event_denominators_are_counted(self):
        labels = np.zeros((3, 14), dtype=int)
        labels[0, :3] = [1, 1, 2]
        labels[1, :3] = [2, 3, 1]
        labels[2, :3] = [0, 1, 2]
        order = np.array([[1, 0, 2], [0, 1, 2], [0, 2, 1]])
        result, _ = score_ranked_labels(labels, order, ks=(1,))
        self.assertEqual(result["reference_positive_count"], 4)
        self.assertEqual(result["positive_preserved_count"], 1)
        self.assertEqual(result["positive_to_negative_count"], 2)
        self.assertEqual(result["positive_to_unknown_count"], 1)
        self.assertEqual(result["reference_positive_preservation"], 0.25)
        self.assertEqual(result["positive_to_negative"], 0.5)
        self.assertEqual(result["positive_to_unknown"], 0.25)
        self.assertEqual(result["negative_to_positive_count"], 2)

    def test_undefined_positive_metrics_are_nan(self):
        labels = np.zeros((2, 14), dtype=int)
        result, _ = score_ranked_labels(labels, np.array([[0, 1], [1, 0]]), ks=(1,))
        self.assertTrue(np.isnan(result["finding_P@1"]))
        self.assertTrue(np.isnan(result["reference_positive_preservation"]))
        self.assertTrue(np.isnan(result["positive_to_negative"]))

    def test_ties_use_one_shared_seeded_gallery_permutation(self):
        result = rank_scores(np.zeros((6, 6)), gallery_seed=2026)
        expected = np.random.default_rng(2026).permutation(6)
        np.testing.assert_array_equal(result["order"], np.tile(expected, (6, 1)))


if __name__ == "__main__":
    unittest.main()
