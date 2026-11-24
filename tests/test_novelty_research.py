"""Causality, run boundaries and fallback behavior of new research models."""

import importlib.util
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from industrial_novelty.models.chiller_regimes import LocalThreshold
from industrial_novelty.models.residual_monitor import (
    ChangeForecast,
    ResidualMonitor,
    VARForecast,
)
from industrial_novelty.models.rocket_novelty import RocketFeatures
from industrial_novelty.models.temporal_neural import _forecaster


class NoveltyResearchTest(unittest.TestCase):
    def test_forecast_monitors_are_prefix_equivalent_and_isolate_runs(self):
        rng = np.random.default_rng(23)
        fit = rng.normal(size=(9, 95, 4))
        ref = rng.normal(size=(8, 95, 4))
        test = rng.normal(size=(2, 95, 4))
        changed = test.copy()
        changed[0, 65:] += 8
        for forecast in (
            VARForecast(),
            VARForecast(independent=True),
            ChangeForecast(),
        ):
            with self.subTest(forecast=forecast):
                with threadpool_limits(limits=2):
                    model = ResidualMonitor(forecast, widths=(8, 16)).fit(fit, ref)
                    full = model.score(test)
                    prefix = model.score(test[:, :65])
                    perturbed = model.score(changed)
                for name, values in full.items():
                    np.testing.assert_allclose(values[:, :65], prefix[name], atol=1e-10)
                    np.testing.assert_allclose(
                        values[:, :65], perturbed[name][:, :65], atol=1e-10
                    )
                    np.testing.assert_allclose(
                        values[1], perturbed[name][1], atol=1e-10
                    )
                self.assertGreater(
                    np.max(perturbed["diagonal"][0]), np.max(full["diagonal"][0])
                )

    def test_local_calibration_pools_beyond_observed_modes(self):
        context = np.arange(100, dtype=float)[:, None] / 100
        model = LocalThreshold().fit(
            context, 2 * context[:, 0] + 1, alpha=0.05, pooled=4
        )
        near, far = model.threshold(np.array([[0.5], [100]]))
        self.assertLess(near, 4)
        self.assertEqual(far, 4)

    def test_unpadded_kernel_ppv_is_invariant_to_constant_channel_shift(self):
        normal = np.random.default_rng(14).normal(size=(16, 24, 3)).astype(np.float32)
        bank = RocketFeatures("valid_ppv", 168)
        bank.fit_transform(normal)
        check = normal[:3] * 1.1 + 0.037
        shifted = check + np.array([1, 5, -3], dtype=np.float32)
        np.testing.assert_array_equal(bank.transform(check), bank.transform(shifted))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional torch dependency")
    def test_tcn_does_not_use_future_inputs(self):
        import torch

        torch.set_num_threads(2)
        net = _forecaster(3).eval()
        signal = torch.randn(2, 3, 32)
        changed = signal.clone()
        changed[:, :, 20:] += 7
        with torch.inference_mode():
            torch.testing.assert_close(net(signal)[..., :20], net(changed)[..., :20])
