"""Separate the forecast and detection timescales of the TEP change monitor."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from run_residual_research import PLAN, StoredScores, tep_faults, tep_normal
from run_tep_early import aggregate, empirical_threshold, endpoints, score_cases
from threadpoolctl import threadpool_limits

from industrial_novelty.models.innovation import moving_mean
from industrial_novelty.models.residual_monitor import ChangeForecast
from industrial_novelty.models.subspace import tail_scale


class ScaleReplay:
    """Share the normal fits and directly read out each forecast and scan width."""

    def fit(self, fit, reference, config):
        self.widths = config["fixed_widths"]
        self.forecast = ChangeForecast().fit(fit)
        self.groups = [
            [self.forecast.horizons.index(h) for h in horizons]
            for horizons in config["forecast_horizons"]
        ]
        errors = self.forecast.residuals(reference)
        pooled = errors.reshape(-1, errors.shape[-1])
        self.center = np.median(pooled, axis=0)
        self.scale = np.maximum(
            1.4826 * np.median(abs(pooled - self.center), axis=0), 0.005
        )
        residuals = (errors - self.center) / self.scale
        self.metrics = {}
        for width in self.widths:
            features = moving_mean(residuals, width)
            center = features.mean(axis=(0, 1))
            spread = np.maximum(features.std(axis=(0, 1)), 0.01)
            squared = ((features - center) / spread) ** 2
            chunks = np.split(squared, len(self.forecast.horizons), axis=-1)
            self.metrics[width] = (
                center,
                spread,
                [
                    tail_scale(
                        np.maximum.reduce(
                            [part.max(axis=-1) for part in (chunks[i] for i in group)]
                        ).ravel(),
                        0.01,
                    )
                    for group in self.groups
                ],
            )
        return self

    def score(self, runs):
        times = endpoints(runs.shape[1]) - 1
        parts = {}
        for start in range(0, len(runs), 32):
            batch = runs[start : start + 32]
            residuals = (self.forecast.residuals(batch) - self.center) / self.scale
            values = {}
            for width, (center, spread, tails) in self.metrics.items():
                positions = times - self.forecast.warmup - width + 1
                valid = positions >= 0
                features = moving_mean(residuals, width)[:, positions[valid]]
                chunks = np.split(
                    ((features - center) / spread) ** 2,
                    len(self.forecast.horizons),
                    axis=-1,
                )
                for group, tail in zip(self.groups, tails, strict=True):
                    name = "h" + "_".join(str(self.forecast.horizons[i]) for i in group)
                    scores = np.zeros((len(batch), len(times)))
                    scores[:, valid] = (
                        np.maximum.reduce([chunks[i].max(axis=-1) for i in group])
                        / tail
                    )
                    values[f"{name}_w{width}"] = scores
                    values.setdefault(f"{name}_multiscale", np.zeros_like(scores))
                    np.maximum(
                        values[f"{name}_multiscale"],
                        scores,
                        out=values[f"{name}_multiscale"],
                    )
            for name, scores in values.items():
                parts.setdefault(name, []).append(scores)
        return {name: np.concatenate(scores) for name, scores in parts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PLAN.parents[1] / "data/raw")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(PLAN.read_text())["tep_scales"]
    with threadpool_limits(limits=4):
        scaler, fit, ref, cal, test = tep_normal(args.data)
        model = ScaleReplay().fit(fit[1], ref[1], config)
        calibration = model.score(cal[1])
        cuts = {
            name: empirical_threshold(values.max(axis=1), 0.05)
            for name, values in calibration.items()
        }

        def evaluate(fault, cohort):
            ids, runs, trips = cohort
            rows = score_cases(
                StoredScores(model.score(runs)), runs, ids, trips, fault, cuts
            )
            print(f"IDV {fault:02d} completed", flush=True)
            return rows

        records = [evaluate(0, test)]
        for fault, cohort in tep_faults(args.data, config["faults"], scaler):
            records.append(evaluate(fault, cohort))
    per_fault, normal, summary = aggregate(pd.concat(records), cuts)
    per_fault.to_csv(args.output / "per_fault.csv", index=False)
    normal.to_csv(args.output / "normal.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    (args.output / "manifest.json").write_text(
        json.dumps({"plan": config, "thresholds": cuts}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
