"""Проверки статистик, train-only PCA и официального ROCKET."""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from industrial_novelty.models.rocketpfn_features import (
    PilotFeatures,
    statistical_features,
)


class StatisticalFeaturesTests(unittest.TestCase):
    def test_exact_statistics_and_slope_per_sample(self) -> None:
        time = np.arange(24, dtype=np.float64)
        windows = np.stack([2 * time + 3, -time + 7], axis=1)[None]
        actual = statistical_features(windows)
        self.assertEqual(actual.shape, (1, 12))
        expected = np.concatenate(
            [
                windows.mean(axis=1)[0],
                windows.std(axis=1, ddof=0)[0],
                [3, -16],
                [49, 7],
                [46, -23],
                [2, -1],
            ]
        )
        np.testing.assert_allclose(actual[0], expected, atol=1e-12)

    def test_52_channels_produce_312_features(self) -> None:
        rng = np.random.default_rng(42)
        self.assertEqual(
            statistical_features(rng.normal(size=(3, 24, 52))).shape, (3, 312)
        )


class PilotFeaturesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.X = np.random.default_rng(42).normal(size=(30, 24, 3)).astype(np.float32)

    def test_query_cannot_change_training_scaler_or_pca(self) -> None:
        model = PilotFeatures(n_components=8)
        fitted = model.fit_transform(self.X)
        scaler_mean = model.scaler_.mean_.copy()
        components = model.pca_.components_.copy()
        before = model.transform(self.X[:5])
        model.transform(self.X[:5] * 100 + 50)
        np.testing.assert_array_equal(model.scaler_.mean_, scaler_mean)
        np.testing.assert_array_equal(model.pca_.components_, components)
        np.testing.assert_array_equal(model.transform(self.X[:5]), before)
        np.testing.assert_allclose(model.transform(self.X), fitted, atol=1e-6)
        self.assertEqual(model.transform(self.X[:0]).shape, (0, 8))
        self.assertEqual(model.metadata()["n_raw_features"], 18)

    def test_constant_columns_removed_using_train_only(self) -> None:
        self.X[:, :, 2] = 4
        model = PilotFeatures(n_components=3)
        model.fit_transform(self.X)
        self.assertEqual(model.n_raw_features_, 18)
        self.assertEqual(model.n_kept_features_, 12)
        query = self.X[:5].copy()
        query[:, :, 2] = 999
        np.testing.assert_array_equal(
            model.transform(query), model.transform(self.X[:5])
        )

    def test_invalid_queries_and_rank_are_rejected(self) -> None:
        model = PilotFeatures(n_components=8)
        with self.assertRaises(RuntimeError):
            model.transform(self.X)
        with self.assertRaises(ValueError):
            model.fit_transform(np.ones_like(self.X))
        with self.assertRaises(ValueError):
            model.fit_transform(self.X[:8])
        model.fit_transform(self.X)
        with self.assertRaises(ValueError):
            model.transform(self.X[:, :, :2])
        bad = self.X.copy()
        bad[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            model.transform(bad)

    @unittest.skipUnless(importlib.util.find_spec("sktime"), "optional sktime missing")
    def test_real_multivariate_rocket_has_max_and_ppv(self) -> None:
        model = PilotFeatures(
            "rocket", n_components=8, n_kernels=100, n_jobs=1, batch_size=7
        )
        train = model.fit_transform(self.X)
        self.assertEqual(model.n_raw_features_, 200)
        self.assertEqual(train.shape, (30, 8))
        panel = model._panel_array(self.X)
        self.assertEqual(panel.shape, (30, 3, 24))
        np.testing.assert_array_equal(panel[0, 1], self.X[0, :, 1])
        np.testing.assert_allclose(model.transform(self.X), train, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
