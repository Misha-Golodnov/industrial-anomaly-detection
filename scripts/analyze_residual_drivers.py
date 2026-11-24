"""Diagnose weak TEP faults in matched post-onset intervals without retraining."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from run_residual_research import PLAN, tep_faults, tep_normal
from threadpoolctl import threadpool_limits

from industrial_novelty.data.schema import ALL_CHANNELS, LAST_NORMAL_SAMPLE
from industrial_novelty.models.residual_monitor import ChangeForecast, VARForecast


def observed(runs, model, stop):
    start = LAST_NORMAL_SAMPLE - model.warmup
    return model.residuals(runs[:, :stop])[:, start:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PLAN.parents[1] / "data/raw")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(PLAN.read_text())["tep_diagnostics"]
    stop = LAST_NORMAL_SAMPLE + config["post_onset_samples"]
    names = np.tile(ALL_CHANNELS, 3)
    horizons = np.repeat((1, 8, 24), len(ALL_CHANNELS))
    rows = []
    with threadpool_limits(limits=4):
        scaler, fit, _, _, normal = tep_normal(args.data)
        change = ChangeForecast().fit(fit[1])
        var = VARForecast().fit(fit[1])
        normal_change = observed(normal[1], change, stop).mean(axis=1)
        normal_center = normal_change.mean(axis=0)
        normal_scale = np.maximum(normal_change.std(axis=0), 1e-8)
        normal_var = observed(normal[1], var, stop)
        innovation_center = normal_var.mean(axis=(0, 1))
        normal_energy = np.mean((normal_var - innovation_center) ** 2, axis=(0, 1))
        for fault, (_, runs, trips) in tep_faults(args.data, config["faults"], scaler):
            valid = runs[trips > stop]
            change_effect = (
                observed(valid, change, stop).mean(axis=(0, 1)) - normal_center
            ) / normal_scale
            energy = np.mean(
                (observed(valid, var, stop) - innovation_center) ** 2, axis=(0, 1)
            )
            rows.extend(
                pd.DataFrame(
                    {
                        "fault": fault,
                        "runs": len(valid),
                        "feature": names,
                        "forecast_horizon": horizons,
                        "change_shift_in_normal_sd": change_effect,
                        "var_residual_energy_ratio": np.tile(
                            energy / np.maximum(normal_energy, 1e-12), 3
                        ),
                        "condenser_loop": np.isin(names, config["condenser_channels"]),
                    }
                ).to_dict("records")
            )
    pd.DataFrame(rows).to_csv(args.output / "residual_drivers.csv", index=False)


if __name__ == "__main__":
    main()
