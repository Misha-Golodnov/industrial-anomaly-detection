"""Summarize the TEP window comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from run_residual_research import paired_normal_differences
from run_tep_early import ROOT, aggregate, paired_differences

BASELINES = ("dynamic_w24_s8", "precision_w24_s8", "mini_w24_s8")


def paired_all_early(rows):
    """Bootstrap shared run IDs over 20 faults to compare 120-minute recall."""
    faults = rows.loc[rows.fault.gt(0)]
    delays = faults.pivot(index="run", columns=["fault", "method"], values="delay_min")
    detected = delays.le(120).T.groupby("method").mean().T
    count = len(detected)
    weights = np.random.default_rng(1043).multinomial(
        count, np.full(count, 1 / count), size=4000
    )
    records = []
    for baseline in BASELINES:
        for name in detected.columns.difference([baseline]):
            delta = (detected[name] - detected[baseline]).to_numpy()
            lower, upper = np.quantile(weights @ delta / count, [0.025, 0.975])
            records.append(
                {
                    "method": name,
                    "baseline": baseline,
                    "delta_recall_by_120min": delta.mean(),
                    "q025": lower,
                    "q975": upper,
                }
            )
    return pd.DataFrame(records)


def summarize(output):
    old = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    mini_dir = output / "minirocket"
    mini = json.loads((mini_dir / "manifest.json").read_text(encoding="utf-8"))
    if old["normal_run_ids"] != mini["normal_run_ids"]:
        raise ValueError("Normal-run splits differ between models.")
    if old["faults"] != mini["faults"]:
        raise ValueError("Fault sets differ between models.")

    rows = pd.concat(
        [
            pd.read_csv(output / "per_run.csv.gz"),
            pd.read_csv(mini_dir / "per_run.csv.gz"),
        ],
        ignore_index=True,
    )
    if rows.duplicated(["fault", "method", "run"]).any():
        raise ValueError("Duplicate fault/method/run results.")
    if rows.method.nunique() != 15 or set(rows.fault) != set(range(21)):
        raise ValueError("Expected 15 methods and all 20 TEP faults.")
    thresholds = {**old["thresholds"], **mini["thresholds"]}
    per_fault, normal, summary = aggregate(rows, thresholds)
    per_fault.to_csv(output / "combined_per_fault.csv", index=False)
    normal.to_csv(output / "combined_normal.csv", index=False)
    summary.to_csv(output / "combined_summary.csv", index=False)
    paired_differences(rows, baselines=BASELINES).to_csv(
        output / "combined_paired_weak.csv", index=False
    )
    paired_normal_differences(rows, baselines=BASELINES).to_csv(
        output / "combined_paired_normal.csv", index=False
    )
    paired_all_early(rows).to_csv(output / "combined_paired_all_early.csv", index=False)
    return rows, per_fault, normal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/tep_window_sensitivity"
    )
    args = parser.parse_args()
    rows, per_fault, normal = summarize(args.output)
    print(
        f"Combined {len(rows)} records, {len(per_fault)} fault/method rows, "
        f"{len(normal)} normal/method rows."
    )
