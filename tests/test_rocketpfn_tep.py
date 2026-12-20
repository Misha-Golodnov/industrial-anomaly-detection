"""Проверки общего окна, метрик и безопасного возобновления E1-E6."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from industrial_novelty.data.scaling import ChannelScaler
from industrial_novelty.data.schema import ALL_CHANNELS
from industrial_novelty.data.windows import windows_from_frame
from industrial_novelty.eval.rocketpfn_tep_analysis import (
    Windows,
    confirm_alarm,
    event_starts,
    run_records,
    stratified_weights,
    summarize_runs,
    weighted_ranks,
    window_metrics,
)
from industrial_novelty.eval.rocketpfn_tep_control import Paused, RunControl
from industrial_novelty.eval.rocketpfn_tep_data import (
    _feature_part,
    label_windows,
    manifest_rows,
)
from industrial_novelty.eval.rocketpfn_tep_scoring import ScorePackets


class TepComparisonTests(unittest.TestCase):
    def test_windows_keep_boundary_and_transition(self) -> None:
        n = 184
        data = pd.DataFrame(
            {name: np.tile(np.arange(1, n + 1), 2) for name in ALL_CHANNELS}
        )
        data = data.assign(
            faultNumber=np.repeat([0, 1], n),
            simulationRun=1,
            sample=np.tile(np.arange(1, n + 1), 2),
        )
        scaler = ChannelScaler().fit(data.loc[data.faultNumber.eq(0)], ALL_CHANNELS)
        windows = windows_from_frame(
            data,
            channels=ALL_CHANNELS,
            window_size=24,
            stride=8,
            scaler=scaler,
            fault_onset_sample=None,
            shutdown_pressure=2990,
            split="fixture",
        )
        meta = label_windows(windows.meta, 161, 3)
        self.assertEqual(windows.X.shape, (42, 24, 52))
        self.assertTrue(meta.loc[meta.fault_number.eq(0), "label"].eq(0).all())
        row = meta.loc[meta.fault_number.eq(1)].tail(4)
        np.testing.assert_array_equal(row.sample_start, [137, 145, 153, 161])
        np.testing.assert_array_equal(row.label, [0, -1, -1, 1])
        np.testing.assert_array_equal(row.label_end, [0, 1, 1, 1])

    def test_window_metrics_ignore_transition(self) -> None:
        score = np.array([4.0, 1.0, 2.0, 9.0, 3.0])
        row = window_metrics(np.array([1, 0, 0, -1, 1]), score > 2.0, score)
        self.assertEqual((row["tp"], row["tn"], row["fp"], row["fn"]), (2, 2, 0, 0))
        self.assertEqual(row["ap"], 1)
        self.assertTrue(
            np.isnan(
                window_metrics(np.zeros(2), np.ones(2, dtype=bool), score[:2])["ap"]
            )
        )

    def test_rules_causal_and_reset(self) -> None:
        values = np.array([1, 1, 0, 1, 1, 0, 1], dtype=bool)
        runs = np.array([0, 0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(
            confirm_alarm(values, runs, 2, 2), [0, 1, 0, 0, 0, 0, 0]
        )
        np.testing.assert_array_equal(
            confirm_alarm(values, runs, 2, 3), [0, 0, 1, 1, 0, 0, 1]
        )
        np.testing.assert_array_equal(event_starts(values, runs), [1, 0, 0, 1, 1, 0, 1])

    def test_pre_fault_alarm_not_detection_and_crossover_available(self) -> None:
        meta = pd.DataFrame(
            {
                "label": [0, 0, -1, 1, 0, 1],
                "label_end": [0, 0, 1, 1, 0, 1],
                "run_index": [0, 1, 1, 1, 2, 2],
                "fault_number": [0, 1, 1, 1, 2, 2],
                "sample_end": [64, 160, 168, 184, 160, 184],
                "onset_sample": [0, 161, 161, 161, 161, 161],
            }
        )
        runs = pd.DataFrame(
            {
                "run_index": [0, 1, 2],
                "source": ["normal", "faulty", "faulty"],
                "fault_number": [0, 1, 2],
                "simulation_run": [1, 1, 1],
                "windows": [1, 3, 2],
            }
        )
        records = run_records(
            Windows.from_meta(meta), runs, np.array([1, 1, 1, 0, 1, 0], dtype=bool), 3
        )
        self.assertEqual(records.delay_samples[1], 7)
        self.assertEqual(records.delay_minutes[1], 21)
        self.assertTrue(np.isnan(records.delay_samples[2]))
        self.assertEqual(summarize_runs(records)["fault_detection_rate"], 0.5)
        self.assertEqual(summarize_runs(records)["false_alarm_events"], 3)

    def test_bootstrap_ranks_with_ties_match_replicated_rows(self) -> None:
        groups = np.repeat(np.arange(4), 2)
        labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        score = np.array([1.0, 2.0, 3.0, 2.0, 4.0, 3.0, 2.0, 5.0])
        order = np.argsort(score)[::-1]
        finish = np.r_[np.diff(score[order]) != 0, True]
        weight = stratified_weights(np.array([0, 0, 1, 1]), repeats=7)
        answer = weighted_ranks(
            labels[order],
            groups[order],
            finish,
            weight,
            weight @ np.array([0, 0, 2, 2]),
            weight @ np.array([2, 2, 0, 0]),
        )
        for w, actual in zip(weight, answer, strict=True):
            repeat = np.repeat(np.arange(len(score)), w[groups])
            np.testing.assert_allclose(
                actual,
                [
                    average_precision_score(labels[repeat], score[repeat]),
                    roc_auc_score(labels[repeat], score[repeat]),
                ],
            )

    def test_resume_reuses_only_committed_matching_packets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "packets"
            packet = ScorePackets(path, {"feature": "same"}, size=5, batch=2)
            packet.put(0, np.array([0.0, 1.0]), {"seconds": 1})
            (path / "block_0000002.part").write_bytes(b"not committed")
            with self.assertRaises(ValueError):
                packet.assemble()
            packet = ScorePackets(path, {"feature": "same"}, size=5, batch=2)
            self.assertIsNotNone(packet.get(0))
            self.assertIsNone(packet.get(2))
            packet.put(2, np.array([2.0, 3.0]), {"seconds": 1})
            packet.put(4, np.array([4.0]), {"seconds": 1})
            self.assertFalse((path / "block_0000002.part").exists())
            np.testing.assert_array_equal(packet.assemble()[0], np.arange(5))
            with self.assertRaises(ValueError):
                ScorePackets(path, {"feature": "different"}, size=5, batch=2)

    def test_manifest_stable_across_chunks(self) -> None:
        runs = pd.DataFrame(
            {
                "source": ["normal", "faulty"],
                "fault_number": [0, 1],
                "simulation_run": [1, 1],
                "run_index": [0, 1],
                "first_sample": [1, 1],
                "pressure_trip_sample": [0, 300],
                "windows": [118, 118],
                "window_start": [0, 118],
                "window_stop": [118, 236],
            }
        )
        protocol = {
            "window": 24,
            "stride": 8,
            "fault_onset_sample": 161,
            "period_minutes": 3,
        }
        result = manifest_rows(runs, protocol)
        from_parts = pd.concat(
            [
                manifest_rows(runs.iloc[:1], protocol),
                manifest_rows(runs.iloc[1:], protocol),
            ],
            ignore_index=True,
        )
        pd.testing.assert_frame_equal(result, from_parts)
        self.assertEqual(result.tabpfn_packet.iloc[127], 0)
        self.assertEqual(result.tabpfn_packet.iloc[128], 1)
        self.assertEqual(result.window_index_in_run.iloc[118], 0)

    def test_stop_file_and_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stop = Path(tmp) / "STOP"
            control = RunControl(stop)
            control.check()
            stop.touch()
            with self.assertRaises(Paused):
                control.check()
            stop.unlink()
            control.check()
            with self.assertRaises(Paused):
                RunControl(stop, 0.001, started=control.started - 4).check()

    def test_feature_shard_selects_only_named_runs(self) -> None:
        n = 24
        data = {k: np.tile(np.arange(n), 3) for k in ALL_CHANNELS}
        data.update(
            faultNumber=np.repeat([1, 1, 2], n),
            simulationRun=np.repeat([1, 2, 1], n),
            sample=np.tile(np.arange(1, n + 1), 3),
        )
        rows = pd.DataFrame(
            {
                "row_start": [0, 48],
                "row_stop": [24, 72],
                "source": "faulty",
                "fault_number": [1, 2],
                "simulation_run": [1, 1],
                "run_index": [0, 1],
                "windows": 1,
                "window_start": [0, 1],
                "window_stop": [1, 2],
            }
        )
        scaler = ChannelScaler().fit(pd.DataFrame(data).iloc[:n], ALL_CHANNELS)
        protocol = {
            "window": 24,
            "stride": 8,
            "fault_onset_sample": 161,
            "period_minutes": 3,
        }
        with patch(
            "industrial_novelty.eval.rocketpfn_tep_data.project",
            side_effect=lambda _, x: np.zeros((len(x), 8)),
        ):
            meta, features, _ = _feature_part(
                rows,
                np.arange(72),
                data,
                {"stats": {"channel_scaler": scaler}},
                protocol,
            )
        np.testing.assert_array_equal(meta.fault_number, [1, 2])
        self.assertEqual(features["stats"].shape, (2, 8))
