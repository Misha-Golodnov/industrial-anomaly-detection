"""Follow up the TEP multihorizon-mean / innovation-energy complementarity."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from run_residual_research import (
    PLAN,
    StoredScores,
    paired_normal_differences,
    tep_faults,
    tep_normal,
)
from run_tep_early import (
    aggregate,
    empirical_threshold,
    endpoints,
    paired_differences,
    score_cases,
)
from threadpoolctl import threadpool_limits

from industrial_novelty.models.residual_monitor import (
    ChangeForecast,
    ResidualMonitor,
    ScoreFusion,
    VARForecast,
)


class ResidualPair:
    def __init__(self, forecaster=None):
        self.forecaster = forecaster if forecaster is not None else ChangeForecast()

    def fit(self, normal, reference):
        self.change = ResidualMonitor(self.forecaster, auxiliary=False).fit(
            normal, reference
        )
        self.var = ResidualMonitor(VARForecast()).fit(normal, reference)
        branches = self.branches(reference)
        self.scale = [
            float(np.quantile(values.max(axis=1), 0.975)) for values in branches
        ]
        self.covariance = ScoreFusion().fit(branches)
        return self

    def branches(self, runs):
        change, energy = [], []
        ends = endpoints(runs.shape[1]) - 1
        for start in range(0, len(runs), 32):
            batch = runs[start : start + 32]
            change.append(self.change.score(batch)["diagonal"][:, ends])
            energy.append(self.var.score(batch)["energy"][:, ends])
        return np.concatenate(change), np.concatenate(energy)

    @staticmethod
    def max_score(branches, scales):
        return np.maximum.reduce(
            [values / scale for values, scale in zip(branches, scales, strict=True)]
        )

    def calibrate(self, runs, config):
        branches = self.branches(runs)
        self.branch_cuts = {
            alpha: [
                empirical_threshold(values.max(axis=1), alpha) for values in branches
            ]
            for alpha in config["branch_budgets"]
        }
        self.joint_cuts = {}
        for name, values in (
            ("max", self.max_score(branches, self.scale)),
            ("cov", self.covariance.score(branches)),
        ):
            self.joint_cuts[name] = {
                alpha: empirical_threshold(values.max(axis=1), alpha)
                for alpha in config["joint_budgets"]
            }
        return {
            **{f"pair_split_{alpha:g}": 1.0 for alpha in self.branch_cuts},
            **{
                f"pair_{method}_{alpha:g}": q
                for method, values in self.joint_cuts.items()
                for alpha, q in values.items()
            },
        }

    def score(self, runs):
        branches = self.branches(runs)
        maximum = self.max_score(branches, self.scale)
        covariance = self.covariance.score(branches)
        return {
            **{
                f"pair_split_{alpha:g}": self.max_score(branches, cuts)
                for alpha, cuts in self.branch_cuts.items()
            },
            **{f"pair_max_{alpha:g}": maximum for alpha in self.joint_cuts["max"]},
            **{f"pair_cov_{alpha:g}": covariance for alpha in self.joint_cuts["cov"]},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PLAN.parents[1] / "data/raw")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--controls",
        type=Path,
        required=True,
        help="Historical controls replayed in the first stage.",
    )
    parser.add_argument(
        "--one-step",
        action="store_true",
        help="Replay the predeclared hard-fault horizon ablation.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN.read_text())
    config = plan["tep_pair"]
    faults = plan["tep"]["faults"]
    forecaster = ChangeForecast()
    if args.one_step:
        config = config | plan["tep_pair_one_step"]
        faults = config["faults"]
        forecaster = ChangeForecast(horizons=(1,), warmup=forecaster.warmup)
    baseline = pd.read_csv(args.controls / "per_run.csv.gz")
    baselines = (
        "tep_dynamic",
        "fusion_split_alpha",
        "innovation_mean_s8",
        "fusion_max",
    )
    baseline = baseline[baseline.method.isin(baselines)].copy()
    baseline = baseline[baseline.fault.isin([0, *faults])]
    started = perf_counter()
    with threadpool_limits(limits=4):
        scaler, fit, ref, cal, test = tep_normal(args.data)
        suite = ResidualPair(forecaster).fit(fit[1], ref[1])
        thresholds = suite.calibrate(cal[1], config)
        (args.output / "manifest.json").write_text(
            json.dumps(
                {
                    "config": config,
                    "faults": faults,
                    "forecast_horizons": forecaster.horizons,
                    "thresholds": thresholds,
                    "branch_limits": suite.branch_cuts,
                    "normal_reference_scales": suite.scale,
                    "normal_reference_rank_correlation": suite.covariance.rank_correlation.tolist(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"Fit and calibration complete in {perf_counter() - started:.1f}s",
            flush=True,
        )

        def evaluate(fault, cohort):
            ids, runs, trips = cohort
            expected = baseline.loc[
                (baseline.fault == fault) & (baseline.method == baselines[0]), "run"
            ].to_numpy()
            if not np.array_equal(ids, expected):
                raise ValueError(
                    f"Baseline run IDs do not match cohort for IDV {fault}."
                )
            result = score_cases(
                StoredScores(suite.score(runs)), runs, ids, trips, fault, thresholds
            )
            print(
                f"IDV {fault:02d} done in {perf_counter() - started:.1f}s", flush=True
            )
            return result

        records = [baseline, evaluate(0, test)]
        for fault, cohort in tep_faults(args.data, faults, scaler):
            records.append(evaluate(fault, cohort))
    baseline_thresholds = (
        pd.read_csv(args.controls / "normal.csv").set_index("method").threshold
    )
    thresholds.update({name: baseline_thresholds[name] for name in baselines})
    rows = pd.concat(records, ignore_index=True)
    per_fault, normal, summary = aggregate(rows, thresholds)
    rows.to_csv(
        args.output / "per_run.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    per_fault.to_csv(args.output / "per_fault.csv", index=False)
    normal.to_csv(args.output / "normal.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    paired_differences(rows, baselines=baselines).to_csv(
        args.output / "paired_weak.csv", index=False
    )
    paired_normal_differences(
        rows, baselines=("tep_dynamic", "fusion_split_alpha")
    ).to_csv(args.output / "paired_normal.csv", index=False)


if __name__ == "__main__":
    main()
