"""Проверки строгого порога, группировки и продолжения расчёта."""

import unittest

import numpy as np

from industrial_novelty.eval.rocketpfn_validation import (
    batch_order,
    context_indices,
    strict_threshold,
)
from industrial_novelty.eval.rocketpfn_validation_report import compare_scores


class RocketPFNValidationTests(unittest.TestCase):
    def test_strict_threshold_respects_empirical_budget_and_ties(self) -> None:
        values = np.arange(300, dtype=float)
        threshold = strict_threshold(values)
        self.assertEqual(threshold, 296.0)
        self.assertEqual((values > threshold).sum(), 3)
        self.assertEqual(strict_threshold(np.array([0, 1, 1, 1]), 0.25), 1.0)
        self.assertEqual(strict_threshold(np.arange(20)), 19.0)
        with self.assertRaises(ValueError):
            strict_threshold(np.array([0, np.nan]))

    def test_dev_stages_keep_identical_completed_packets(self) -> None:
        for mode in ("B1", "B2", "B3", "B4", "B5"):
            prefix, lengths = batch_order(np.arange(1200), mode, 64)
            final, final_lengths = batch_order(np.arange(4500), mode, 64)
            np.testing.assert_array_equal(prefix, final[:1200])
            self.assertEqual(lengths, final_lengths[: len(lengths)])
            np.testing.assert_array_equal(np.sort(final), np.arange(4500))
        self.assertEqual(batch_order(np.arange(1200), "B1", 64)[1][-1], 48)

    def test_context_round_robin_covers_distinct_runs_first(self) -> None:
        runs = np.repeat(np.arange(300), 60)
        a = context_indices(runs, 42)
        np.testing.assert_array_equal(a, context_indices(runs, 42))
        self.assertEqual(len(np.unique(a[:500])), 500)
        self.assertEqual(len(np.unique(runs[a[:100]])), 100)
        self.assertEqual(len(np.unique(runs[a[:200]])), 200)
        self.assertEqual(len(np.unique(runs[a[:500]])), 300)

    def test_run_change_differs_from_window_change(self) -> None:
        base = np.array([3, 0, 0, 0, 0, 0, 0, 1], dtype=float)
        other = np.array([3, 2, 0, 0, 2, 0, 0, 1], dtype=float)
        runs = np.repeat([10, 20], 4)
        row = compare_scores(base, other, runs, 1.0, 1.0)
        self.assertEqual(row["n_window_flips"], 2)
        self.assertEqual(row["n_run_flips"], 1)
        self.assertEqual(row["window_fpr_diff"], 0.25)
        self.assertEqual(row["run_far_diff"], 0.5)
        self.assertGreaterEqual(row["window_flip_hi"], row["window_flip_lo"])
