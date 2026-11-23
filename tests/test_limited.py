"""Small RData roundtrips for the opt-in memory-bounded TEP reader."""

from __future__ import annotations

import shutil
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyreadr

from industrial_novelty.data.experiment import (
    ExperimentConfig,
    build_experiment,
    split_run_ids,
)
from industrial_novelty.data.limited import (
    LimitedTEPLoader,
    iter_tep_fault_frames,
    load_tep_run_ids,
)
from industrial_novelty.data.loading import load_tep_file


def source_frame(faults=(0,), runs=range(1, 11), length=12):
    records = []
    for fault in faults:
        for run in runs:
            for sample in range(1, length + 1):
                records.append(
                    (fault, run, sample, run + sample / 100, fault + sample / 20)
                )
    return pd.DataFrame(
        records,
        columns=[
            "faultNumber",
            "simulationRun",
            "sample",
            "xmeas_1",
            "xmeas_7",
        ],
    ).astype(float)


class LimitedReaderTests(unittest.TestCase):
    def test_builder_keeps_full_split_scaler_windows_and_labels(self):
        self.write("TEP_FaultFree_Training.RData", source_frame(length=200))
        self.write("TEP_FaultFree_Testing.RData", source_frame(length=200))
        self.write("TEP_Faulty_Testing.RData", source_frame(faults=(1, 2), length=200))
        config = ExperimentConfig(
            data_dir=self.directory,
            window_size=12,
            stride=6,
            channels=("xmeas_1",),
            max_runs=2,
            val_fraction=0.2,
            seed=0,
        )
        ordinary = build_experiment(config)
        limited = build_experiment(config, loader=LimitedTEPLoader(config))
        np.testing.assert_allclose(ordinary.scaler.mean_, limited.scaler.mean_)
        np.testing.assert_allclose(ordinary.scaler.scale_, limited.scaler.scale_)
        for role in ("train", "val", "normal_test"):
            left, right = getattr(ordinary, role), getattr(limited, role)
            pd.testing.assert_frame_equal(left.meta, right.meta)
            np.testing.assert_allclose(left.X, right.X)
        for left, right in zip(
            ordinary.iter_faulty_test((1, 2)),
            limited.iter_faulty_test((1, 2)),
            strict=True,
        ):
            pd.testing.assert_frame_equal(left.batch.meta, right.batch.meta)
            np.testing.assert_allclose(left.batch.X, right.batch.X)
        with self.assertRaises(ValueError):
            build_experiment(
                config, loader=LimitedTEPLoader(ExperimentConfig(max_runs=3))
            )

    def setUp(self):
        self.fixture_root = Path(__file__).resolve().parent / ".limited-fixtures"
        self.fixture_root.mkdir(exist_ok=True, mode=0o755)
        self.directory = self.fixture_root / uuid.uuid4().hex
        self.directory.mkdir(mode=0o755)

    def tearDown(self):
        target = self.directory.resolve()
        if not target.is_relative_to(self.fixture_root.resolve()):
            raise RuntimeError(
                "Refusing to remove a fixture outside its test directory."
            )
        shutil.rmtree(target)

    def write(self, name, frame):
        path = self.directory / name
        pyreadr.write_rdata(path, frame, df_name="tep_fixture")
        return path

    def test_metadata_is_compact_and_names_object(self):
        path = self.write("TEP_Faulty_Testing.RData", source_frame((1, 2), range(1, 4)))
        metadata = load_tep_run_ids(path)
        self.assertEqual(metadata.object_name, "tep_fixture")
        self.assertEqual(metadata.row_count, 72)
        self.assertEqual(len(metadata.runs), 6)
        self.assertEqual(
            metadata.columns[:3], ("faultNumber", "simulationRun", "sample")
        )
        self.assertEqual(metadata.runs.n_rows.tolist(), [12] * 6)

    def test_fault_batches_keep_all_runs_and_requested_order(self):
        path = self.write("TEP_Faulty_Testing.RData", source_frame((1, 2, 3)))
        expected = load_tep_file(path)
        actual = dict(iter_tep_fault_frames(path, [3, 1], batch_size=1))
        self.assertEqual(list(actual), [3, 1])
        for fault, frame in actual.items():
            pd.testing.assert_frame_equal(
                frame.reset_index(drop=True),
                expected[expected.faultNumber.eq(fault)].reset_index(drop=True),
            )

    def test_training_selection_splits_full_run_ids_before_cap(self):
        frame = source_frame()
        path = self.write("TEP_FaultFree_Training.RData", frame)
        config = ExperimentConfig(max_runs=2, val_fraction=0.3, seed=8)
        loader = LimitedTEPLoader(config)
        train, validation = split_run_ids(np.arange(1, 11), val_fraction=0.3, seed=8)
        chosen = set(train[:2]) | set(validation[:2])
        expected = load_tep_file(path)
        expected = expected.loc[expected.simulationRun.isin(chosen)].reset_index(
            drop=True
        )
        actual = loader(path)
        pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected)
        self.assertEqual(loader.metadata[path.name]["selected_rows"], 48)
        np.testing.assert_array_equal(loader.training_split[0], train[:2])
        np.testing.assert_array_equal(loader.training_split[1], validation[:2])

    def test_normal_and_fault_test_select_first_runs_of_each_family(self):
        loader = LimitedTEPLoader(ExperimentConfig(max_runs=2))
        for name, frame in [
            ("TEP_FaultFree_Testing.RData", source_frame()),
            ("TEP_Faulty_Testing.RData", source_frame((1, 2, 3))),
        ]:
            with self.subTest(name=name):
                path = self.write(name, frame)
                expected = load_tep_file(path)
                expected = expected.loc[
                    expected.simulationRun.isin([1, 2])
                ].reset_index(drop=True)
                actual = loader(path)
                pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected)

    def test_zero_validation_keeps_training_only(self):
        path = self.write("TEP_FaultFree_Training.RData", source_frame())
        loader = LimitedTEPLoader(ExperimentConfig(max_runs=2, val_fraction=0))
        result = loader(path)
        self.assertEqual(sorted(result.simulationRun.unique()), [1, 2])

    def test_schema_order_and_noncontiguous_runs_are_rejected(self):
        frame = source_frame()
        bad_order = frame[
            ["simulationRun", "faultNumber", "sample", "xmeas_1", "xmeas_7"]
        ]
        path = self.write("bad_order.RData", bad_order)
        with self.assertRaises(ValueError):
            load_tep_run_ids(path)
        mixed = frame.iloc[np.r_[0:6, 12:18, 6:12, 18 : len(frame)]].reset_index(
            drop=True
        )
        path = self.write("noncontiguous.RData", mixed)
        with self.assertRaisesRegex(ValueError, "noncontiguous"):
            load_tep_run_ids(path)

    def test_missing_samples_and_fractional_ids_are_rejected(self):
        frame = source_frame()
        frame.loc[3, "sample"] = 9
        with self.assertRaises(ValueError):
            load_tep_run_ids(self.write("missing.RData", frame))
        frame = source_frame()
        frame.loc[0, "simulationRun"] = 1.5
        with self.assertRaises(ValueError):
            load_tep_run_ids(self.write("fraction.RData", frame))

    def test_private_api_version_guard_and_explicit_cap(self):
        with (
            patch(
                "industrial_novelty.data.limited.importlib.metadata.version",
                return_value="0.5.7",
            ),
            self.assertRaisesRegex(RuntimeError, "0.5.8"),
        ):
            load_tep_run_ids(self.directory / "not_read.RData")
        with self.assertRaises(ValueError):
            LimitedTEPLoader(ExperimentConfig(max_runs=None))


if __name__ == "__main__":
    unittest.main()
