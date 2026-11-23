"""Replay new residual monitors and frozen historical TEP controls."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from run_tep_early import (
    ROOT,
    aggregate,
    empirical_threshold,
    endpoints,
    paired_differences,
    runs_from_frame,
    score_cases,
)
from run_tep_fusion import BRANCHES, FusionReplay, combine_scores
from threadpoolctl import threadpool_limits

from industrial_novelty.data.experiment import split_run_ids
from industrial_novelty.data.limited import iter_tep_fault_frames
from industrial_novelty.data.loading import load_tep_file
from industrial_novelty.data.scaling import ChannelScaler
from industrial_novelty.data.schema import ALL_CHANNELS
from industrial_novelty.models.residual_monitor import (
    ChangeForecast,
    ResidualMonitor,
    ScoreFusion,
    VARForecast,
)

PLAN = ROOT / "configs/novelty_research_2026-11-23.json"
ALPHAS = (0.025, 0.05, 0.10)
FUSION_NAMES = (
    "tep_dynamic",
    "innovation_mean_s8",
    "var_precision",
    "var_adaptive",
    "var_energy",
)


def tep_normal(data):
    train = load_tep_file(data / "TEP_FaultFree_Training.RData")
    fit_ids, _ = split_run_ids(train.simulationRun, val_fraction=0.2, seed=0)
    mask = train.simulationRun.isin(fit_ids)
    scaler = ChannelScaler().fit(train.loc[mask], ALL_CHANNELS)
    fit = runs_from_frame(train.loc[mask], scaler)
    reference = runs_from_frame(train.loc[~mask], scaler)
    del train
    normal = load_tep_file(data / "TEP_FaultFree_Testing.RData")
    normal_ids = np.sort(normal.simulationRun.unique())
    np.random.default_rng(20261030).shuffle(normal_ids)
    cal_mask = normal.simulationRun.isin(normal_ids[:200])
    calibration = runs_from_frame(normal.loc[cal_mask], scaler)
    test = runs_from_frame(normal.loc[~cal_mask], scaler)
    return scaler, fit, reference, calibration, test


def tep_faults(data, faults, scaler):
    """Stage the Rieth fault test in bounded-memory batches of complete runs."""
    source = data / "TEP_Faulty_Testing.RData"
    stat = source.stat()
    version = hashlib.sha256(
        f"{stat.st_size}:{stat.st_mtime_ns}".encode()
        + scaler.mean_.tobytes()
        + scaler.scale_.tobytes()
    ).hexdigest()[:16]
    cache = data / ".novelty_research_cache" / version
    cache.mkdir(parents=True, exist_ok=True)
    missing = [fault for fault in faults if not (cache / f"{fault:02}.npz").exists()]
    if missing:
        with TemporaryDirectory(dir=cache) as staging:
            for fault, frame in iter_tep_fault_frames(source, missing):
                ids, values, trips = runs_from_frame(frame, scaler)
                if not np.array_equal(ids, np.arange(1, 501)) or values.shape[1] != 960:
                    raise ValueError(
                        f"Expected 500 complete Rieth test runs for IDV {fault}."
                    )
                item = Path(staging) / f"{fault:02}.npz"
                np.savez(item, ids=ids.astype(int), values=values, trips=trips)
                item.replace(cache / item.name)
                print(f"Cached full test runs for IDV {fault:02d}", flush=True)
    for fault in faults:
        with np.load(cache / f"{fault:02}.npz") as loaded:
            yield fault, (loaded["ids"], loaded["values"], loaded["trips"])


def paired_normal_differences(rows, baselines):
    normal = rows.loc[rows.fault.eq(0)]
    alarms = normal.assign(
        alarm=normal.alarm_before_onset | normal.delay_min.notna()
    ).pivot(index="run", columns="method", values="alarm")
    count = len(alarms)
    weights = np.random.default_rng(1043).multinomial(
        count, np.full(count, 1 / count), size=4000
    )
    records = []
    for baseline in baselines:
        for name in alarms.columns.difference([baseline]):
            delta = (alarms[name].astype(int) - alarms[baseline].astype(int)).to_numpy()
            lower, upper = np.quantile(weights @ delta / count, [0.025, 0.975])
            records.append(
                {
                    "method": name,
                    "baseline": baseline,
                    "delta_fpr": delta.mean(),
                    "q025": lower,
                    "q975": upper,
                }
            )
    return pd.DataFrame(records)


class ResidualReplay:
    def fit(self, train, reference):
        self.baseline = FusionReplay().fit(train, reference)
        self.monitors = {
            "var": ResidualMonitor(VARForecast()),
            "ar": ResidualMonitor(VARForecast(independent=True), auxiliary=False),
            "change": ResidualMonitor(ChangeForecast(), auxiliary=False),
        }
        for model in self.monitors.values():
            model.fit(train, reference)
        ref = self.branches(reference)
        self.fusion = ScoreFusion().fit([ref[name] for name in FUSION_NAMES])
        return self

    def branches(self, runs):
        scores = self.baseline.branch_scores(runs)
        pieces = {}
        times = endpoints(runs.shape[1]) - 1
        for start in range(0, len(runs), 32):
            batch = runs[start : start + 32]
            for prefix, model in self.monitors.items():
                for name, values in model.score(batch).items():
                    pieces.setdefault(f"{prefix}_{name}", []).append(values[:, times])
        scores.update({name: np.concatenate(values) for name, values in pieces.items()})
        return scores

    def calibrate(self, runs):
        # Fit the historical branch-budget rule on the same cohort as before.
        self.baseline.calibrate(runs)
        result = self.score(runs)
        return {
            alpha: {
                name: (
                    1.0
                    if name == "fusion_split_alpha"
                    else empirical_threshold(values.max(axis=1), alpha)
                )
                for name, values in result.items()
                if alpha == 0.05 or name != "fusion_split_alpha"
            }
            for alpha in ALPHAS
        }

    def score(self, runs):
        scores = self.branches(runs)
        base = {name: scores[name] for name in BRANCHES}
        scores.update(
            combine_scores(
                base, self.baseline.reference_scales, self.baseline.branch_limits
            )
        )
        scores["residual_cov_fusion"] = self.fusion.score(
            [scores[name] for name in FUSION_NAMES]
        )
        return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(PLAN.read_text())["tep"]
    started = perf_counter()
    with threadpool_limits(limits=4):
        scaler, fit, ref, cal, test = tep_normal(args.data)
        suite = ResidualReplay().fit(fit[1], ref[1])
        thresholds = suite.calibrate(cal[1])
        manifest = {
            "plan": config,
            "window": 24,
            "stride": 8,
            "splits": {
                name: cohort[0].tolist()
                for name, cohort in zip(
                    ("fit", "reference", "calibration", "test"),
                    (fit, ref, cal, test),
                    strict=True,
                )
            },
            "thresholds": thresholds,
            "fusion_names": FUSION_NAMES,
            "fusion_rank_correlation": suite.fusion.rank_correlation.tolist(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        }
        (args.output / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        print(
            f"Fit and calibration complete in {perf_counter() - started:.1f}s",
            flush=True,
        )
        records = {alpha: [] for alpha in ALPHAS}

        def evaluate(fault, cohort):
            ids, runs, trips = cohort
            scores = suite.score(runs)
            for alpha, limits in thresholds.items():
                available = {name: scores[name] for name in limits}
                records[alpha].append(
                    score_cases(
                        StoredScores(available), runs, ids, trips, fault, limits
                    )
                )
            print(
                f"IDV {fault:02d} done in {perf_counter() - started:.1f}s", flush=True
            )

        evaluate(0, test)
        for fault, cohort in tep_faults(args.data, config["faults"], scaler):
            evaluate(fault, cohort)
        summaries = []
        for alpha, tables in records.items():
            rows = pd.concat(tables, ignore_index=True)
            per_fault, normal, summary = aggregate(rows, thresholds[alpha])
            summaries.append(summary.assign(alpha=alpha))
            if alpha == config["alpha"]:
                rows.to_csv(
                    args.output / "per_run.csv.gz",
                    index=False,
                    compression={"method": "gzip", "mtime": 0},
                )
                per_fault.to_csv(args.output / "per_fault.csv", index=False)
                normal.to_csv(args.output / "normal.csv", index=False)
                paired_differences(
                    rows,
                    baselines=(
                        "tep_dynamic",
                        "innovation_mean_s8",
                        "fusion_split_alpha",
                    ),
                ).to_csv(args.output / "paired_weak.csv", index=False)
                paired_normal_differences(
                    rows, ("tep_dynamic", "fusion_split_alpha")
                ).to_csv(args.output / "paired_normal.csv", index=False)
        pd.concat(summaries, ignore_index=True).to_csv(
            args.output / "summary.csv", index=False
        )


class StoredScores:
    def __init__(self, scores):
        self.scores = scores

    def score(self, runs):
        return self.scores


if __name__ == "__main__":
    main()
