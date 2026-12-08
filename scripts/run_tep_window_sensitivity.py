"""Compare window lengths and strides on TEP."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from run_residual_research import tep_faults, tep_normal
from run_rocket_research import (
    TransformSpec,
    WARMUP,
    decision_times,
    fit_sample,
    make_rows,
    windows_at,
)
from run_tep_early import (
    ROOT,
    DynamicReplay,
    aggregate,
    empirical_threshold,
    paired_differences,
)
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

from industrial_novelty.models.chiller_precision import ReferencePrecision

WIDTHS = (12, 24, 48)
STRIDES = (4, 8, 16)
FIRST_DECISION = WARMUP
ALPHA = 0.05
FIT_WINDOWS = 3072


class WindowSensitivity:
    def fit(self, fit_runs, reference_runs):
        self.models = {}
        for width in WIDTHS:
            spec = TransformSpec(width=width)
            training = fit_sample(
                fit_runs, spec, FIT_WINDOWS, np.random.default_rng(0)
            )
            reference = fit_sample(
                reference_runs, spec, FIT_WINDOWS, np.random.default_rng(1)
            )
            self.models[width] = (
                DynamicReplay().fit(training),
                ReferencePrecision("raw").fit(training, reference),
            )
        return self

    @staticmethod
    def configurations():
        return [(width, 8) for width in WIDTHS] + [
            (24, stride) for stride in STRIDES if stride != 8
        ]

    @staticmethod
    def method_names(width, stride):
        return f"dynamic_w{width}_s{stride}", f"precision_w{width}_s{stride}"

    @property
    def strides(self):
        return {
            name: stride
            for width, stride in self.configurations()
            for name in self.method_names(width, stride)
        }

    def score(self, runs):
        pieces = {name: [] for name in self.strides}
        for left in range(0, len(runs), 16):
            batch = runs[left : left + 16]
            for width, stride in self.configurations():
                ends = decision_times(batch.shape[1], stride)
                windows = windows_at(batch, ends, width)
                shape = len(batch), len(ends)
                dynamic, precision = self.models[width]
                evidence = (
                    dynamic.dynamic.score(windows).reshape(shape) - dynamic.center
                ) / dynamic.spread
                # Keep the EWMA decay over eight samples the same for every stride.
                rate = 1 - 0.8 ** (stride / 8)
                dynamic_score = lfilter([rate], [1, -(1 - rate)], evidence, axis=1)
                dynamic_name, precision_name = self.method_names(width, stride)
                pieces[dynamic_name].append(dynamic_score)
                pieces[precision_name].append(precision.score(windows).reshape(shape))
        result = {name: np.concatenate(blocks) for name, blocks in pieces.items()}
        if any(not np.isfinite(values).all() for values in result.values()):
            raise ValueError("Window scores must be finite.")
        return result


def run(data, output, faults):
    started = perf_counter()
    scaler, fit, reference, calibration, test = tep_normal(data)
    suite = WindowSensitivity().fit(fit[1], reference[1])
    calibration_scores = suite.score(calibration[1])
    thresholds = {
        name: empirical_threshold(values.max(axis=1), ALPHA)
        for name, values in calibration_scores.items()
    }
    print(f"Fit and calibration finished in {perf_counter() - started:.1f}s", flush=True)

    def evaluate(fault, cohort):
        scores = suite.score(cohort[1])
        rows = make_rows(scores, cohort, fault, thresholds, suite.strides)
        print(f"IDV {fault}: {len(cohort[0])} runs", flush=True)
        return rows

    records = [evaluate(0, test)]
    for fault, cohort in tep_faults(data, faults, scaler):
        records.append(evaluate(fault, cohort))
    rows = pd.concat(records, ignore_index=True)
    per_fault, normal, summary = aggregate(rows, thresholds)

    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(
        output / "per_run.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    per_fault.to_csv(output / "per_fault.csv", index=False)
    normal.to_csv(output / "normal.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    if {3, 9, 15}.issubset(faults):
        paired_differences(
            rows, baselines=("dynamic_w24_s8", "precision_w24_s8")
        ).to_csv(output / "paired_weak.csv", index=False)
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "data_doi": "10.7910/DVN/6C3JR1",
                "faults": faults,
                "widths": WIDTHS,
                "strides": STRIDES,
                "first_decision_sample": FIRST_DECISION,
                "fit_windows_per_model": FIT_WINDOWS,
                "threshold_alpha_per_normal_run": ALPHA,
                "thresholds": thresholds,
                "normal_run_ids": {
                    name: cohort[0].astype(int).tolist()
                    for name, cohort in zip(
                        ("fit", "reference", "calibration", "test"),
                        (fit, reference, calibration, test),
                        strict=True,
                    )
                },
                "runtime_seconds": perf_counter() - started,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/tep_window_sensitivity"
    )
    parser.add_argument(
        "--faults", type=int, nargs="+", default=list(range(1, 21))
    )
    args = parser.parse_args()
    if len(set(args.faults)) != len(args.faults) or not set(args.faults) <= set(
        range(1, 21)
    ):
        parser.error("Faults must be distinct IDV numbers from 1 to 20.")
    with threadpool_limits(limits=4):
        run(args.data, args.output, args.faults)
