"""Проверки соглашения об оценках и изоляции случайности адаптера TabPFN."""

from __future__ import annotations

import importlib.util
import random
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from industrial_novelty.models.tabpfn_novelty import TabPFNNormalContext

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "Нужна дополнительная группа rocketpfn с PyTorch")
class TabPFNNormalContextTests(unittest.TestCase):
    def setUp(self) -> None:
        import torch

        class FakeDensity:
            def fit(self, X: np.ndarray) -> FakeDensity:
                self.context = X.copy()
                return self

            def set_categorical_features(self, indices: list[int]) -> None:
                self.categorical_features = indices

            def outliers(self, X: np.ndarray, n_permutations: int) -> torch.Tensor:
                self.n_permutations = n_permutations
                self.random_draws = (random.random(), np.random.random(), torch.rand(1))
                return torch.tensor(X[:, 0], dtype=torch.float32)

        self.fake = FakeDensity()
        self.model = TabPFNNormalContext(Path("unused.ckpt"), n_permutations=3)
        with patch.object(self.model, "_make_model", return_value=self.fake):
            self.model.fit(np.arange(24, dtype=np.float32).reshape(6, 4))

    def test_exact_negative_density_and_batch_boundaries(self) -> None:
        values = np.arange(20, dtype=np.float32).reshape(5, 4)
        scores = self.model.score(values, batch_size=2)
        np.testing.assert_array_equal(scores, -values[:, 0])
        self.assertEqual(self.fake.n_permutations, 3)
        self.assertEqual(self.fake.categorical_features, [])
        self.assertEqual(self.model.last_raw_format_["shape"], [1])
        self.assertEqual(self.model.last_raw_format_["type"], "torch.Tensor")

    def test_restore_caller_random_states(self) -> None:
        import torch

        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)
        before_python = random.getstate()
        before_numpy = np.random.get_state()
        before_torch = torch.random.get_rng_state().clone()
        self.model.score(np.ones((3, 4), dtype=np.float32))
        self.assertEqual(random.getstate(), before_python)
        after_numpy = np.random.get_state()
        np.testing.assert_array_equal(after_numpy[1], before_numpy[1])
        self.assertEqual(after_numpy[2:], before_numpy[2:])
        self.assertTrue(torch.equal(before_torch, torch.random.get_rng_state()))

    def test_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            self.model.score(np.full((2, 4), np.nan))
        with self.assertRaises(ValueError):
            self.model.score(np.ones((2, 3)))
        with self.assertRaises(ValueError):
            self.model.score(np.ones((2, 4)), batch_size=0)
        with self.assertRaises(RuntimeError):
            TabPFNNormalContext(Path("unused.ckpt")).score(np.ones((2, 4)))
        self.assertEqual(self.model.score(np.empty((0, 4))).shape, (0,))

    def test_invalid_native_output_is_rejected(self) -> None:
        import torch

        with (
            patch.object(
                self.fake, "outliers", return_value=torch.tensor([float("nan")])
            ),
            self.assertRaises(ValueError),
        ):
            self.model.score(np.ones((1, 4)))
        with (
            patch.object(self.fake, "outliers", return_value=torch.ones((1, 1))),
            self.assertRaises(ValueError),
        ):
            self.model.score(np.ones((1, 4)))


if __name__ == "__main__":
    unittest.main()
