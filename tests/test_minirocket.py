"""Guard axis mapping, score sign, fit-only scaling and batched inference."""

import importlib.util
import unittest

import numpy as np

from industrial_novelty.models.minirocket import MiniRocketNoveltyIndex


@unittest.skipUnless(
    importlib.util.find_spec("sktime"), "optional sktime runtime missing"
)
class MiniRocketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(21)
        cls.X = rng.normal(size=(40, 24, 3)).astype(np.float32)
        cls.model = MiniRocketNoveltyIndex(n_kernels=84, batch_size=7, n_jobs=1).fit(
            cls.X
        )

    def test_axis_mapping_and_actual_features(self):
        mapped = self.model._panel_array(self.X)
        np.testing.assert_array_equal(mapped[0, 1], self.X[0, :, 1])
        self.assertEqual(mapped.shape, (40, 3, 24))
        self.assertEqual(self.model.n_features_out_, 84)

    def test_batch_scoring_matches_head_and_does_not_fit_on_test(self):
        changed = self.X[:12] * 4 + 2
        mean_before = self.model.scaler_.mean_.copy()
        Z = self.model.transformer_.transform(self.model._panel_array(changed))
        expected = -self.model.head_.decision_function(
            self.model.scaler_.transform(np.asarray(Z, dtype=np.float32))
        )
        actual = self.model.score(changed)
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        np.testing.assert_array_equal(mean_before, self.model.scaler_.mean_)
        self.assertEqual(self.model.score(self.X[:0]).shape, (0,))

    def test_shape_mismatch_and_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            self.model.score(self.X[:, :, :2])
        bad = self.X[:2].copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.model.score(bad)

    def test_train_cap_is_explicit_and_repeatable(self):
        model = MiniRocketNoveltyIndex(
            n_kernels=84, max_train_windows=16, n_jobs=1
        ).fit(self.X)
        expected = np.sort(
            np.random.default_rng(0).choice(len(self.X), 16, replace=False)
        )
        np.testing.assert_array_equal(model.fit_indices_, expected)
        self.assertEqual(model.n_train_windows_, 16)

    def test_reusing_feature_map_and_head_matches_the_end_to_end_detector(self):
        train = self.model.transform_features(self.X)
        head = MiniRocketNoveltyIndex().fit_feature_head(train)
        query = self.X[:11] * 2
        np.testing.assert_allclose(
            head.score_features(self.model.transform_features(query)),
            self.model.score(query),
            atol=1e-10,
        )


if __name__ == "__main__":
    unittest.main()
