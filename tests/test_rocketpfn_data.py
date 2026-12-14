"""Проверки разделения нормальных прогонов и отсутствия утечки в масштаб каналов."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from industrial_novelty.data.rocketpfn import NormalPilotData, prepare_normal_pilot
from industrial_novelty.data.schema import ALL_CHANNELS


def normal_frame() -> pd.DataFrame:
    """Синтетические прогоны только для тестирования программного контракта."""
    run = np.repeat(np.arange(1, 41), 48)
    sample = np.tile(np.arange(1, 49), 40)
    values = {
        "faultNumber": np.zeros(len(run), dtype=np.int32),
        "simulationRun": run,
        "sample": sample,
    }
    for index, channel in enumerate(ALL_CHANNELS):
        values[channel] = run * (index + 1) * 0.1 + np.sin(sample / (index + 2))
    values["xmeas_7"] = np.full(len(run), 2700.0)
    values["xmv_11"] = np.full(len(run), 7.0)
    return pd.DataFrame(values)


class RocketPFNDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path("normal-only-pilot-tests")
        self.path = self.root / "TEP_FaultFree_Training.RData"
        self.digest = hashlib.sha256(b"mock-normal-data-source").hexdigest()
        self.frame = normal_frame()

    def prepare(
        self, frame: pd.DataFrame | None = None, **kwargs: int
    ) -> NormalPilotData:
        params = {
            "seed": 42,
            "train_runs": 6,
            "dev_runs": 2,
            "calibration_runs": 2,
            "test_runs": 2,
            "window_size": 4,
            "stride": 2,
        }
        params.update(kwargs)
        source = self.frame if frame is None else frame
        with (
            patch(
                "industrial_novelty.data.rocketpfn.load_tep_file", return_value=source
            ) as loader,
            patch(
                "industrial_novelty.data.rocketpfn._sha256", return_value=self.digest
            ) as checksum,
        ):
            result = prepare_normal_pilot(self.root, **params)
        loader.assert_called_once_with(self.path)
        checksum.assert_called_once_with(self.path)
        return result

    def test_runs_are_disjoint_and_windows_keep_all_channels(self) -> None:
        data = self.prepare()
        self.assertEqual(set(data.parts), {"train", "dev", "calibration", "test"})
        all_runs: set[int] = set()
        for role, batch in data.parts.items():
            ids = set(batch.meta.simulation_run)
            self.assertFalse(all_runs & ids)
            all_runs.update(ids)
            self.assertEqual(batch.X.shape[1:], (4, 52))
            self.assertEqual(batch.channel_names, ALL_CHANNELS)
            self.assertTrue((batch.meta.fault_number == 0).all())
            self.assertTrue((batch.meta.label == 0).all())
            self.assertEqual(set(batch.meta.split), {role})
        self.assertEqual(len(data.parts["train"]), 6 * 23)

    def test_held_out_values_never_change_scaler_or_training_windows(self) -> None:
        original = self.prepare()
        held_out = [
            run
            for role in ("dev", "calibration", "test")
            for run in original.audit["selected_run_roles"][role]
        ]
        changed = self.frame.copy()
        changed.loc[changed.simulationRun.isin(held_out), "xmeas_1"] = 1e9
        repeated = self.prepare(changed)
        np.testing.assert_array_equal(original.scaler.mean_, repeated.scaler.mean_)
        np.testing.assert_array_equal(original.scaler.scale_, repeated.scaler.scale_)
        np.testing.assert_array_equal(
            original.parts["train"].X, repeated.parts["train"].X
        )
        self.assertGreater(repeated.parts["test"].X[:, :, 0].mean(), 1e6)
        train_ids = original.audit["selected_run_roles"]["train"]
        raw_train = self.frame.loc[
            self.frame.simulationRun.isin(train_ids), list(ALL_CHANNELS)
        ]
        np.testing.assert_allclose(original.scaler.mean_, raw_train.mean().to_numpy())
        self.assertEqual(original.audit["scaler_fit_rows"], len(raw_train))

    def test_nested_contexts_and_source_manifest_are_reproducible(self) -> None:
        first = self.prepare()
        second = self.prepare()
        np.testing.assert_array_equal(first.train_order, second.train_order)
        small = first.nested_context_indices(20)
        large = first.nested_context_indices(100)
        np.testing.assert_array_equal(small, large[:20])
        self.assertEqual(len(set(large)), 100)
        np.testing.assert_array_equal(np.sort(first.train_order), np.arange(138))
        small[0] = -1
        self.assertNotEqual(first.train_order[0], -1)
        self.assertEqual(first.audit["source_sha256"], self.digest)
        json.dumps(first.audit, allow_nan=False)
        self.assertIn("xmv_11", first.audit["constant_training_channels"])

    def test_fault_data_are_rejected_even_if_not_selected(self) -> None:
        modified = self.frame.copy()
        modified.loc[0, "faultNumber"] = 3
        with self.assertRaisesRegex(ValueError, "faultNumber=0"):
            self.prepare(modified)

    def test_nan_and_inf_are_rejected(self) -> None:
        for value in (np.nan, np.inf):
            modified = self.frame.copy()
            modified.loc[0, "xmv_1"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "NaN"):
                self.prepare(modified)

    def test_duplicate_identifiers_and_missing_samples_are_rejected(self) -> None:
        duplicate = pd.concat([self.frame, self.frame.iloc[:1]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Повторяются"):
            self.prepare(duplicate)
        missing = self.frame.drop(index=4)
        with self.assertRaisesRegex(ValueError, "непрерывные"):
            self.prepare(missing)

    def test_missing_channel_and_excess_run_budget_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "столбцы"):
            self.prepare(self.frame.drop(columns="xmv_11"))
        with self.assertRaisesRegex(ValueError, "доступно"):
            self.prepare(train_runs=100)

    def test_invalid_context_budget_is_rejected(self) -> None:
        data = self.prepare()
        for size in (0, -1, 139, 1.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                data.nested_context_indices(size)

    def test_same_roles_are_preserved_when_run_caps_change(self) -> None:
        small = self.prepare(train_runs=2)
        larger = self.prepare(train_runs=6)
        self.assertEqual(small.audit["full_run_roles"], larger.audit["full_run_roles"])
        self.assertEqual(
            small.audit["selected_run_roles"]["train"],
            larger.audit["selected_run_roles"]["train"][:2],
        )


if __name__ == "__main__":
    unittest.main()
