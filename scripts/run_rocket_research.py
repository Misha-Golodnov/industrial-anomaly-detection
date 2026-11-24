"""Normal-only ROCKET and temporal network ablations on identical TEP replays."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from run_residual_research import PLAN, tep_faults, tep_normal
from run_tep_early import (
    aggregate,
    alarm_times,
    empirical_threshold,
    paired_differences,
    window_array,
)
from run_tep_fusion import FusionReplay
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

from industrial_novelty.data.schema import LAST_NORMAL_SAMPLE, SAMPLE_PERIOD_MINUTES
from industrial_novelty.models.minirocket import MiniRocketNoveltyIndex
from industrial_novelty.models.residual_monitor import ScoreFusion
from industrial_novelty.models.rocket_novelty import (
    NoveltyHead,
    RocketFeatures,
    add_window_moments,
)
from industrial_novelty.models.subspace import WindowMomentIndex
from industrial_novelty.models.temporal_neural import TemporalNeuralIndex

WARMUP = 48
ALPHA = 0.05
CONTROL_FAMILIES = ("tep_dynamic", "innovation_mean", "split_alpha")


def windows_at(runs, ends, width):
    index = ends[:, None] + np.arange(-width, 0)
    return runs[:, index].reshape(-1, width, runs.shape[-1])


def decision_times(length, stride):
    return np.arange(WARMUP, length + 1, stride)


@dataclass(frozen=True)
class TransformSpec:
    kind: str = "mini"
    width: int = 24
    stride: int = 8
    count: int = 672

    @property
    def name(self):
        return f"{self.kind}_w{self.width}_s{self.stride}_k{self.count}"


def configurations(config):
    base = TransformSpec()
    candidates = dict.fromkeys(
        [
            base,
            *(TransformSpec(width=w) for w in config["windows"]),
            *(TransformSpec(stride=s) for s in config["strides"]),
            *(TransformSpec(count=k) for k in config["mini_features"]),
            TransformSpec(kind="valid_ppv"),
            TransformSpec(kind="multi", count=84),
            TransformSpec(kind="rocket", count=336),
        ]
    )
    return list(candidates)


def fit_sample(runs, spec, maximum, rng):
    times = decision_times(runs.shape[1], spec.stride)
    choices = np.sort(
        rng.choice(
            len(runs) * len(times), min(maximum, len(runs) * len(times)), replace=False
        )
    )
    run, end = np.divmod(choices, len(times))
    index = times[end, None] + np.arange(-spec.width, 0)
    return runs[run[:, None], index]


def stability(normal_run_maxima):
    """Normal-only cross-fold threshold reproducibility; no fault labels."""
    folds = np.array_split(
        np.random.default_rng(2113).permutation(normal_run_maxima), 5
    )
    deviations = []
    for i, held_out in enumerate(folds):
        other = np.concatenate([fold for j, fold in enumerate(folds) if i != j])
        q = empirical_threshold(other, ALPHA)
        deviations.append(((held_out > q).mean() - ALPHA) ** 2)
    spread = max(
        np.quantile(normal_run_maxima, 0.75) - np.quantile(normal_run_maxima, 0.25),
        1e-10,
    )
    tails = np.array([np.quantile(fold, 0.90) for fold in folds])
    return float(np.mean(deviations) + 0.01 * tails.std() / spread)


class ConvolutionAblation:
    def __init__(self, spec, config):
        self.spec, self.config = spec, config
        self.transform = RocketFeatures(spec.kind, spec.count, seed=config["seed"])

    def fit(self, train, reference):
        features = self.transform.fit_transform(train)
        self.n_outputs = features.shape[1]
        self.models = {}
        self.selection = []
        if self.spec.kind == "mini":
            ref_windows = windows_at(
                reference,
                decision_times(reference.shape[1], self.spec.stride),
                self.spec.width,
            )
            ref = self.transform.transform(ref_windows)
            grid = [
                (nu, gamma)
                for nu in self.config["svm_nu"]
                for gamma in self.config["svm_gamma_multiplier"]
            ]
            if self.spec != TransformSpec():
                grid = [(0.05, 1.0)]
            best = np.inf
            for nu, gamma in grid:
                head = MiniRocketNoveltyIndex(
                    nu=nu, gamma=gamma / self.n_outputs, cache_size_mb=512
                ).fit_feature_head(features)
                maxima = (
                    head.score_features(ref).reshape(len(reference), -1).max(axis=1)
                )
                loss = stability(maxima)
                self.selection.append(
                    {
                        "transform": self.spec.name,
                        "nu": nu,
                        "gamma_multiplier": gamma,
                        "normal_loss": loss,
                    }
                )
                if (nu, gamma) == (0.05, 1.0):
                    self.models["svm_default"] = head.score_features
                if loss < best:
                    best = loss
                    self.models["svm_normal"] = head.score_features
                    self.selected = {
                        "nu": nu,
                        "gamma_multiplier": gamma,
                        "normal_loss": loss,
                    }
            if len(grid) == 1:
                self.models.pop("svm_normal")
        if self.spec == TransformSpec():
            for kind in ("iforest", "lof", "mahalanobis"):
                self.models[kind] = (
                    NoveltyHead(kind, seed=self.config["seed"]).fit(features).score
                )
            self.models["moments_mahalanobis"] = (
                NoveltyHead("mahalanobis")
                .fit(add_window_moments(features, train))
                .score
            )
            self.models["moments_only_mahalanobis"] = (
                NoveltyHead("mahalanobis")
                .fit(add_window_moments(features[:, :0], train))
                .score
            )
        if self.spec.kind != "mini":
            self.models["mahalanobis"] = NoveltyHead("mahalanobis").fit(features).score
        return self

    def score(self, windows):
        features = self.transform.transform(windows)
        scores = {}
        for label, head in self.models.items():
            values = features
            if label == "moments_mahalanobis":
                values = add_window_moments(features, windows)
            if label == "moments_only_mahalanobis":
                values = add_window_moments(features[:, :0], windows)
            scores[f"{self.spec.name}_{label}"] = head(values)
        return scores

    def invariance(self, normal):
        windows = normal[:128]
        features = self.transform.transform(windows)
        shifts = np.linspace(-0.75, 0.75, windows.shape[-1], dtype=np.float32)
        variants = {
            "constant_channel_offset": windows + shifts,
            "reversed_time": windows[:, ::-1].copy(),
        }
        scale = np.maximum(features.std(axis=0), 0.01)
        return [
            {
                "transform": self.spec.name,
                "perturbation": name,
                "mean_absolute_feature_change_in_normal_sd": np.mean(
                    abs(self.transform.transform(changed) - features) / scale
                ),
                "mean_absolute_window_mean_change": np.mean(
                    abs(windows.mean(axis=1) - changed.mean(axis=1))
                ),
            }
            for name, changed in variants.items()
        ]


class RocketReplay:
    def fit(self, train, reference, config):
        import torch

        torch.set_num_threads(3)
        self.baseline = FusionReplay().fit(train, reference)
        self.convolution = []
        self.diagnostics = []
        for spec in configurations(config):
            sampled = fit_sample(
                train,
                spec,
                config["max_fit_windows"],
                np.random.default_rng(config["seed"]),
            )
            model = ConvolutionAblation(spec, config).fit(sampled, reference)
            self.convolution.append(model)
            self.diagnostics.extend(
                model.invariance(
                    windows_at(
                        reference[:3],
                        decision_times(reference.shape[1], spec.stride),
                        spec.width,
                    )
                )
            )
            print(f"Fit {spec.name} ({model.n_outputs} features)", flush=True)
        sample = fit_sample(
            train,
            TransformSpec(),
            config["max_fit_windows"],
            np.random.default_rng(config["seed"]),
        )
        self.neural = {
            kind: TemporalNeuralIndex(kind, seed=config["seed"]).fit(sample)
            for kind in ("autoencoder", "tcn")
        }
        self.moments = WindowMomentIndex().fit(sample)
        self.fusion_names = (
            "tep_dynamic_s8",
            "window_moments",
            "mini_w24_s8_k672_mahalanobis",
        )
        reference_scores = self.branches(reference)
        self.fusion = ScoreFusion().fit(
            [reference_scores[name] for name in self.fusion_names]
        )
        self.variants = {
            name: self.get_stride(name)
            for name in [*reference_scores, "rocket_cov_fusion", "rocket_max_fusion"]
        }
        return self

    @staticmethod
    def get_stride(name):
        return (
            4
            if "_s4_" in name or name.endswith("_s4")
            else 16
            if "_s16_" in name or name.endswith("_s16")
            else 8
        )

    def controls(self, runs, stride, innovations):
        replay = self.baseline.dynamic
        # Keep the EWMA decay per sample constant across decision frequencies.
        rate = 1 - 0.8 ** (stride / 8)
        start = 24 + (WARMUP - 24) % stride
        times = np.arange(start, runs.shape[1] + 1, stride)
        dynamic = replay.dynamic.score(window_array(runs, times)).reshape(len(runs), -1)
        dynamic = lfilter(
            [rate], [1, rate - 1], (dynamic - replay.center) / replay.spread, axis=1
        )
        valid = times >= WARMUP
        return dynamic[:, valid], innovations[:, times[valid] - 1]

    def branches(self, runs):
        scores = {}
        for start in range(0, len(runs), 24):
            part = runs[start : start + 24]
            innovations = self.baseline.innovation.score_mean(part)
            batch = {}
            by_grid = {}
            for stride in (4, 8, 16):
                dynamic, mean = self.controls(part, stride, innovations)
                batch[f"tep_dynamic_s{stride}"] = dynamic
                batch[f"innovation_mean_s{stride}"] = mean
            for model in self.convolution:
                spec = model.spec
                key = spec.width, spec.stride
                windows = by_grid.get(key)
                if windows is None:
                    windows = windows_at(
                        part, decision_times(part.shape[1], spec.stride), spec.width
                    )
                    by_grid[key] = windows
                for name, values in model.score(windows).items():
                    batch[name] = values.reshape(len(part), -1)
            normal_grid = by_grid[24, 8]
            batch["window_moments"] = self.moments.score(normal_grid).reshape(
                len(part), -1
            )
            for name, model in self.neural.items():
                batch[name] = model.score(normal_grid).reshape(len(part), -1)
            for name, values in batch.items():
                scores.setdefault(name, []).append(values)
        return {name: np.concatenate(values) for name, values in scores.items()}

    def score(self, runs):
        scores = self.branches(runs)
        branches = [scores[name] for name in self.fusion_names]
        scores["rocket_cov_fusion"] = self.fusion.score(branches)
        scores["rocket_max_fusion"] = self.fusion.max_score(branches)
        return scores


def make_rows(scores, cohort, fault, thresholds, strides):
    ids, runs, trips = cohort
    tables = []
    for name, values in scores.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite scores for {name}")
        ends = decision_times(runs.shape[1], strides[name])
        prior, first, crossing = alarm_times(values, ends, thresholds[name], trips)
        tables.append(
            pd.DataFrame(
                {
                    "fault": fault,
                    "method": name,
                    "run": ids,
                    "alarm_before_onset": prior,
                    "delay_min": (first - LAST_NORMAL_SAMPLE) * SAMPLE_PERIOD_MINUTES,
                    "crossing_delay_min": (crossing - LAST_NORMAL_SAMPLE)
                    * SAMPLE_PERIOD_MINUTES,
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PLAN.parents[1] / "data/raw")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(PLAN.read_text())["rocket"]
    started = perf_counter()
    with threadpool_limits(limits=3):
        scaler, train, reference, calibration, test = tep_normal(args.data)
        suite = RocketReplay().fit(train[1], reference[1], config)
        cal = suite.score(calibration[1])
        thresholds = {
            name: empirical_threshold(values.max(axis=1), ALPHA)
            for name, values in cal.items()
        }
        branch_cuts = {}
        for stride in (4, 8, 16):
            branch_cuts[stride] = [
                empirical_threshold(cal[f"{branch}_s{stride}"].max(axis=1), ALPHA / 2)
                for branch in CONTROL_FAMILIES[:2]
            ]
            name = f"split_alpha_s{stride}"
            thresholds[name] = 1.0
            suite.variants[name] = stride
        print(
            f"Fit and calibration complete in {perf_counter() - started:.1f}s",
            flush=True,
        )
        (args.output / "manifest.json").write_text(
            json.dumps(
                {
                    "config": config,
                    "thresholds": thresholds,
                    "stride_by_method": suite.variants,
                    "split_alpha_branch_thresholds": branch_cuts,
                    "first_decision_sample": WARMUP,
                    "full_run_alpha": ALPHA,
                    "feature_backends": {
                        "mini": "sktime",
                        "multi": "aeon",
                        "rocket": "aeon",
                        "valid_ppv": "KernelBank",
                    },
                    "transforms": [
                        {**asdict(model.spec), "outputs": model.n_outputs}
                        for model in suite.convolution
                    ],
                    "normal_selected_svm": {
                        model.spec.name: model.selected
                        for model in suite.convolution
                        if model.selection
                    },
                    "neural_training_loss": {
                        name: model.losses_ for name, model in suite.neural.items()
                    },
                    "fusion_names": suite.fusion_names,
                    "fusion_rank_correlation": suite.fusion.rank_correlation.tolist(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        pd.DataFrame(
            [trial for model in suite.convolution for trial in model.selection]
        ).to_csv(args.output / "normal_selection.csv", index=False)
        pd.DataFrame(suite.diagnostics).to_csv(
            args.output / "invariance.csv", index=False
        )

        def evaluate(fault, cohort):
            scores = suite.score(cohort[1])
            for stride, cuts in branch_cuts.items():
                scores[f"split_alpha_s{stride}"] = np.maximum.reduce(
                    [
                        scores[f"{branch}_s{stride}"] / cut
                        for branch, cut in zip(CONTROL_FAMILIES[:2], cuts, strict=True)
                    ]
                )
            frame = make_rows(scores, cohort, fault, thresholds, suite.variants)
            print(
                f"IDV {fault:02d} complete in {perf_counter() - started:.1f}s",
                flush=True,
            )
            return frame

        tables = [evaluate(0, test)]
        for fault, cohort in tep_faults(args.data, config["faults"], scaler):
            tables.append(evaluate(fault, cohort))
    rows = pd.concat(tables, ignore_index=True)
    per_fault, normal, summary = aggregate(rows, thresholds)
    rows.to_csv(
        args.output / "per_run.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    per_fault.to_csv(args.output / "per_fault.csv", index=False)
    normal.to_csv(args.output / "normal.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    intervals = []
    for stride in (4, 8, 16):
        selected = [name for name, step in suite.variants.items() if step == stride]
        intervals.append(
            paired_differences(
                rows[rows.method.isin(selected)],
                baselines=(f"tep_dynamic_s{stride}", f"split_alpha_s{stride}"),
            )
        )
    pd.concat(intervals, ignore_index=True).to_csv(
        args.output / "paired_weak.csv", index=False
    )


if __name__ == "__main__":
    main()
