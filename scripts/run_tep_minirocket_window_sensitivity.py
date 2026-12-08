"""Compare MiniRocket window settings on TEP."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from run_residual_research import tep_faults, tep_normal
from run_rocket_research import (
    TransformSpec,
    decision_times,
    fit_sample,
    make_rows,
    windows_at,
)
from run_tep_early import ROOT, aggregate, empirical_threshold, paired_differences
from run_tep_window_sensitivity import ALPHA, FIRST_DECISION, FIT_WINDOWS, WIDTHS
from threadpoolctl import threadpool_limits

from industrial_novelty.models.minirocket import MiniRocketNoveltyIndex

KERNELS = 672
BATCH_RUNS = 8
METHODS = {
    "mini_w12_s8": 8,
    "mini_w24_s8": 8,
    "mini_w48_s8": 8,
    "mini_w24_s4": 4,
    "mini_w24_s16": 16,
}


class MiniRocketWindowSensitivity:
    def fit(self, fit_runs):
        self.models = {}
        self.details = {}
        for width in WIDTHS:
            training = fit_sample(
                fit_runs,
                TransformSpec(width=width),
                FIT_WINDOWS,
                np.random.default_rng(0),
            )
            model = MiniRocketNoveltyIndex(
                n_kernels=KERNELS,
                max_train_windows=None,
                batch_size=512,
                nu=0.05,
                gamma="scale",
                cache_size_mb=512,
                n_jobs=4,
                seed=0,
            )
            features = model.fit_transform_features(training)
            # Use the same SVM settings as the earlier ROCKET experiment.
            model.gamma = 1.0 / model.n_features_out_
            model.fit_feature_head(features)
            self.models[width] = model
            self.details[str(width)] = {
                "features": model.n_features_out_,
                "fit_windows": model.n_train_windows_,
                "svm_support_vectors": model.n_support_,
                "transform_fit_seconds": model.transform_fit_seconds_,
                "svm_fit_seconds": model.svm_fit_seconds_,
                "gamma": model.gamma,
            }
            print(
                f"Fit MiniRocket width {width}: {model.n_features_out_} features",
                flush=True,
            )
        return self

    def score(self, runs):
        pieces = {name: [] for name in METHODS}
        for left in range(0, len(runs), BATCH_RUNS):
            batch = runs[left : left + BATCH_RUNS]
            for width in WIDTHS:
                stride = 4 if width == 24 else 8
                ends = decision_times(batch.shape[1], stride)
                windows = windows_at(batch, ends, width)
                values = self.models[width].anomaly_score(windows).reshape(
                    len(batch), len(ends)
                )
                if width == 24:
                    # The step 8 and 16 grids are subsets of the step 4 grid.
                    pieces["mini_w24_s4"].append(values)
                    pieces["mini_w24_s8"].append(values[:, ::2])
                    pieces["mini_w24_s16"].append(values[:, ::4])
                else:
                    pieces[f"mini_w{width}_s8"].append(values)
        result = {name: np.concatenate(blocks) for name, blocks in pieces.items()}
        if any(not np.isfinite(values).all() for values in result.values()):
            raise ValueError("MiniRocket scores must be finite.")
        return result


def run(data, output, faults):
    started = perf_counter()
    scaler, fit, reference, calibration, test = tep_normal(data)
    suite = MiniRocketWindowSensitivity().fit(fit[1])
    cal_scores = suite.score(calibration[1])
    thresholds = {
        name: empirical_threshold(values.max(axis=1), ALPHA)
        for name, values in cal_scores.items()
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "data_doi": "10.7910/DVN/6C3JR1",
                "faults": faults,
                "methods": METHODS,
                "first_decision_sample": FIRST_DECISION,
                "fit_windows_per_width": FIT_WINDOWS,
                "n_kernels": KERNELS,
                "nu": 0.05,
                "threshold_alpha_per_normal_run": ALPHA,
                "thresholds": thresholds,
                "model_details": suite.details,
                "normal_run_ids": {
                    name: cohort[0].astype(int).tolist()
                    for name, cohort in zip(
                        ("fit", "reference", "calibration", "test"),
                        (fit, reference, calibration, test),
                        strict=True,
                    )
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Fit and calibration finished in {perf_counter() - started:.1f}s", flush=True)

    def evaluate(fault, cohort):
        scores = suite.score(cohort[1])
        rows = make_rows(scores, cohort, fault, thresholds, METHODS)
        print(
            f"IDV {fault}: {len(cohort[0])} runs, "
            f"{perf_counter() - started:.1f}s elapsed",
            flush=True,
        )
        return rows

    records = [evaluate(0, test)]
    for fault, cohort in tep_faults(data, faults, scaler):
        records.append(evaluate(fault, cohort))
    rows = pd.concat(records, ignore_index=True)
    per_fault, normal, summary = aggregate(rows, thresholds)
    rows.to_csv(
        output / "per_run.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    per_fault.to_csv(output / "per_fault.csv", index=False)
    normal.to_csv(output / "normal.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    if {3, 9, 15}.issubset(faults):
        paired_differences(rows, baselines=("mini_w24_s8",)).to_csv(
            output / "paired_weak.csv", index=False
        )
    manifest_file = output / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest["runtime_seconds"] = perf_counter() - started
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/tep_window_sensitivity/minirocket"
    )
    parser.add_argument("--faults", type=int, nargs="+", default=list(range(1, 21)))
    args = parser.parse_args()
    if len(set(args.faults)) != len(args.faults) or not set(args.faults) <= set(
        range(1, 21)
    ):
        parser.error("Faults must be distinct IDV numbers from 1 to 20.")
    with threadpool_limits(limits=4):
        run(args.data, args.output, args.faults)
