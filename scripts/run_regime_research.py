"""Normal-only regime drift replay on RP-1043 for global/local detectors."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from run_ashrae_benchmark import empirical_threshold, metrics
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from industrial_novelty.data.ashrae import FAULTS, chiller_windows, normal_split
from industrial_novelty.models.chiller_directions import (
    ConditionalResidual,
    FeatureGaussian,
    SequentialResidual,
    contiguous_groups,
)
from industrial_novelty.models.chiller_precision import ReferencePrecision
from industrial_novelty.models.chiller_regimes import (
    CommissionedResidual,
    LocalThreshold,
    RegimeResidual,
    operating_context,
)
from industrial_novelty.models.residual_monitor import ScoreFusion
from industrial_novelty.models.rocket_novelty import RocketNovelty

PLAN = Path(__file__).resolve().parents[1] / "configs/novelty_research_2026-11-23.json"
ENSEMBLE = ("ashrae_precision", "thermo_dynamic", "mini_mahalanobis")
LOCAL = ("ashrae_precision", "regime_cluster", "regime_load_cluster")


class ChillerSuite:
    def fit(self, fit, reference, seed):
        self.statistical = {
            "ashrae_precision": ReferencePrecision("raw"),
            "raw_lw": FeatureGaussian("raw"),
            "invariant_precision": ReferencePrecision("invariant"),
            "conditional_poly1": ConditionalResidual("raw"),
            "regime_static": RegimeResidual(changes=False),
            "regime_global": RegimeResidual(),
            "regime_cluster": RegimeResidual(clusters=4, seed=seed),
            "regime_load_global": RegimeResidual(load=True),
            "regime_load_cluster": RegimeResidual(load=True, clusters=4, seed=seed),
            "regime_thermo_cluster": RegimeResidual(
                kind="thermo", clusters=4, seed=seed
            ),
        }
        for model in self.statistical.values():
            model.fit(fit.X, reference.X)
        self.dynamic = SequentialResidual(ConditionalResidual("thermo")).fit(
            fit.X, reference.X
        )
        self.scaler = StandardScaler().fit(fit.X.reshape(-1, fit.X.shape[-1]))
        self.rocket = RocketNovelty("mini", 336, seed=seed).fit(self._scaled(fit.X))
        ref = self.branches(reference)
        self.fusion = ScoreFusion().fit([ref[name] for name in ENSEMBLE])
        return self

    def _scaled(self, X):
        return self.scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

    def branches(self, batch):
        return {
            **{name: model.score(batch.X) for name, model in self.statistical.items()},
            "thermo_dynamic": self.dynamic.score(batch.X, batch.meta),
            "mini_mahalanobis": self.rocket.score(self._scaled(batch.X)),
        }

    def score(self, batch):
        scores = self.branches(batch)
        branches = [scores[name] for name in ENSEMBLE]
        scores["cov_fusion"] = self.fusion.score(branches)
        scores["max_fusion"] = self.fusion.max_score(branches)
        return scores


def decisions(suite, calibration, alpha):
    raw = suite.score(calibration)
    pooled = {name: empirical_threshold(values, alpha) for name, values in raw.items()}
    ctx = operating_context(calibration.X)
    local = {
        name: LocalThreshold().fit(ctx, raw[name], alpha=alpha, pooled=pooled[name])
        for name in LOCAL
    }
    return pooled, local


def score_ratios(suite, batch, pooled, local):
    raw = suite.score(batch)
    ctx = operating_context(batch.X)
    base = {name: value / max(pooled[name], 1e-10) for name, value in raw.items()}
    base.update(
        {
            f"{name}_local_cut": raw[name] / np.maximum(model.threshold(ctx), 1e-10)
            for name, model in local.items()
        }
    )
    if not all(np.isfinite(values).all() for values in base.values()):
        raise ValueError("Nonfinite ASHRAE decision scores.")
    return base


def run_metrics(values, batch):
    alarms = values > 1
    block_alarm = pd.Series(alarms).groupby(batch.meta.block).max().mean()
    first = []
    for group in contiguous_groups(batch.meta):
        active = alarms[group]
        first.append(1 + active.argmax() if active.any() else np.nan)
    first = np.array(first)
    return {
        "block_alarm_rate": block_alarm,
        "segment_by_3_decisions": (first <= 3).mean(),
        "segment_median_decisions_detected": float(np.median(first[np.isfinite(first)]))
        if np.isfinite(first).any()
        else np.nan,
    }


def evaluate(suite, key, calibration, normal, fault_batches, alpha, transition_cut):
    pooled, local = decisions(suite, calibration, alpha)
    norm = score_ratios(suite, normal, pooled, local)
    transient = np.ptp(normal.X[:, :, 1], axis=1) > transition_cut
    normal_rows = [
        {
            **key,
            "method": name,
            "window_fpr": (values > 1).mean(),
            "transition_window_fpr": (values[transient] > 1).mean()
            if transient.any()
            else np.nan,
            "steady_window_fpr": (values[~transient] > 1).mean()
            if (~transient).any()
            else np.nan,
            "normal_windows": len(values),
            "transition_windows": int(transient.sum()),
            **run_metrics(values, normal),
        }
        for name, values in norm.items()
    ]
    fault_rows = []
    for (fault, severity), batch in fault_batches.items():
        faulty = score_ratios(suite, batch, pooled, local)
        y = np.r_[np.zeros(len(normal.X)), np.ones(len(batch.X))]
        for name, values in faulty.items():
            fault_rows.append(
                {
                    **key,
                    "method": name,
                    "fault": fault,
                    "severity": severity,
                    "fault_windows": len(values),
                    **metrics(norm[name], values, 1),
                    "pauc05": roc_auc_score(y, np.r_[norm[name], values], max_fpr=0.05),
                    **run_metrics(values, batch),
                }
            )
    return normal_rows, fault_rows, pooled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=PLAN.parents[1] / "data/raw/ashrae_public"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(PLAN.read_text())["ashrae"]
    window = config["window"]
    base = chiller_windows(args.data / "normal10.csv", window=window)
    all_faults = {
        (fault, level): chiller_windows(
            args.data / f"{fault}{10 * level}.csv", window=window
        )
        for fault in FAULTS
        for level in (1, 2, 3, 4)
    }
    results, normal_results, splits = [], [], []
    with threadpool_limits(limits=3):
        for band in config["bands"]:
            protocol = "blocked" if band is None else f"hold{band}"
            fault_batches = (
                all_faults
                if band is None
                else {
                    case: batch.take(
                        np.flatnonzero(batch.meta.temperature_band.eq(band))
                    )
                    for case, batch in all_faults.items()
                }
            )
            for seed in config["seeds"]:
                parts, assignments = normal_split(base, seed, held_out_band=band)
                suite = ChillerSuite().fit(parts["fit"], parts["reference"], seed)
                transition_cut = float(
                    np.quantile(np.ptp(parts["reference"].X[:, :, 1], axis=1), 0.80)
                )
                protocols = [(protocol, parts["calibration"], parts["test"])]
                commissioned_fit = None
                if band == 50:
                    normal = parts["test"]
                    blocks = np.sort(normal.meta.block.unique())
                    early = normal.meta.block.isin(blocks[: len(blocks) // 2])
                    target_calibration = normal.take(np.flatnonzero(early))
                    later_test = normal.take(np.flatnonzero(~early))
                    protocols.extend(
                        [
                            ("hold50_source_later", parts["calibration"], later_test),
                            ("hold50_commissioned", target_calibration, later_test),
                        ]
                    )
                    first_three = normal.meta.block.isin(blocks[:3])
                    next_two = normal.meta.block.isin(blocks[3:5])
                    commissioned_fit = normal.take(np.flatnonzero(first_three))
                    protocols.append(
                        (
                            "hold50_commissioned_refit",
                            normal.take(np.flatnonzero(next_two)),
                            later_test,
                        )
                    )
                for name, cal, norm in protocols:
                    target_fit_blocks = []
                    if name == "hold50_commissioned_refit":
                        target_fit_blocks = sorted(
                            commissioned_fit.meta.block.unique().tolist()
                        )
                        for label in (
                            "regime_global",
                            "regime_load_global",
                            "regime_thermo_cluster",
                        ):
                            source = suite.statistical[label]
                            fitted = CommissionedResidual(source).fit(
                                commissioned_fit.X
                            )
                            suite.statistical[f"{label}_target_refit"] = fitted
                    key = {"protocol": name, "seed": seed}
                    n, f, thresholds = evaluate(
                        suite,
                        key,
                        cal,
                        norm,
                        fault_batches,
                        config["alpha"],
                        transition_cut,
                    )
                    normal_results.extend(n)
                    results.extend(f)
                    splits.append(
                        {
                            **key,
                            "source_assignment": assignments,
                            "target_fit_blocks": target_fit_blocks,
                            "calibration_blocks": sorted(
                                cal.meta.block.unique().tolist()
                            ),
                            "normal_test_blocks": sorted(
                                norm.meta.block.unique().tolist()
                            ),
                            "thresholds": thresholds,
                            "transition_cut": transition_cut,
                            "fusion_rank_correlation": suite.fusion.rank_correlation.tolist(),
                        }
                    )
                print(f"{protocol} seed {seed} completed", flush=True)
    frame, normal = pd.DataFrame(results), pd.DataFrame(normal_results)
    frame.to_csv(args.output / "per_fault.csv", index=False)
    normal.to_csv(args.output / "normal.csv", index=False)
    keys = ["protocol", "method", "seed", "severity"]
    per_seed = frame.groupby(keys, as_index=False)[
        [
            "recall",
            "auroc",
            "pauc05",
            "block_alarm_rate",
            "segment_by_3_decisions",
            "segment_median_decisions_detected",
        ]
    ].mean()
    per_seed = per_seed.merge(
        normal[
            [
                "protocol",
                "method",
                "seed",
                "window_fpr",
                "transition_window_fpr",
                "steady_window_fpr",
                "block_alarm_rate",
            ]
        ].rename(columns={"block_alarm_rate": "normal_block_alarm_rate"}),
        on=keys[:-1],
        validate="many_to_one",
    )
    per_seed.to_csv(args.output / "per_seed.csv", index=False)
    per_seed.groupby(["protocol", "method", "severity"], as_index=False).mean(
        numeric_only=True
    ).drop(columns="seed").to_csv(args.output / "summary.csv", index=False)
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "config": config,
                "ensemble": ENSEMBLE,
                "mini_backend": "sktime",
                "splits": splits,
                "segment_delay": "Decision count since first observed valid faulty window in a contiguous artificial segment.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
