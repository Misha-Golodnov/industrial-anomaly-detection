"""Таблицы и парный bootstrap по целым прогонам RocketPFN."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from industrial_novelty.eval.rocketpfn_validation import (
    BATCH_MODES,
    CRITERIA,
    STAGES,
    strict_threshold,
)


def load_packets(
    folder: Path, role: str, n: int
) -> tuple[np.ndarray, pd.DataFrame] | None:
    values = np.full(n, np.nan)
    rows = []
    for path in sorted(folder.glob(f"{role}_[0-9][0-9][0-9][0-9].json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        positions = np.asarray(row["positions"])
        mask = positions < n
        if mask.any() and not mask.all():
            raise ValueError(f"Пакет пересекает границу Dev: {path.name}.")
        if mask.all():
            if np.isfinite(values[positions]).any():
                raise ValueError(f"Два пакета содержат одно окно: {path.name}.")
            values[positions] = row["scores"]
            rows.append(
                {k: v for k, v in row.items() if k not in {"positions", "scores"}}
                | {"n_windows": len(positions)}
            )
    if not np.isfinite(values).all():
        return None
    return values, pd.DataFrame(rows)


def run_blocks(runs: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(runs == r) for r in np.unique(runs)]


def bootstrap_means(
    values: np.ndarray, blocks: list[np.ndarray], samples: np.ndarray
) -> np.ndarray:
    lengths = np.asarray([len(block) for block in blocks])
    sums = np.asarray([values[block].sum() for block in blocks])
    return sums[samples].sum(axis=1) / lengths[samples].sum(axis=1)


def confidence(row: dict, key: str, values: np.ndarray) -> None:
    row[f"{key}_lo"], row[f"{key}_hi"] = np.quantile(values, [0.025, 0.975])


def bootstrap_spearman(
    base: np.ndarray, other: np.ndarray, blocks: list[np.ndarray], samples: np.ndarray
) -> np.ndarray:
    """Повторно ранжировать целые выборки из прогонов с общими индексами."""
    estimates = np.empty(len(samples))
    if len(set(map(len, blocks))) > 1:
        for i, selection in enumerate(samples):
            rows = np.concatenate([blocks[r] for r in selection])
            estimates[i] = spearmanr(base[rows], other[rows]).statistic
        return estimates
    matrix = np.stack(blocks)
    center = (samples.shape[1] * matrix.shape[1] + 1) / 2
    for start in range(0, len(samples), 32):
        block = samples[start : start + 32]
        rows = matrix[block].reshape(len(block), -1)
        x = rankdata(base[rows], axis=1) - center
        y = rankdata(other[rows], axis=1) - center
        denominator = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        estimates[start : start + len(block)] = np.divide(
            np.einsum("ij,ij->i", x, y),
            denominator,
            out=np.full(len(block), np.nan),
            where=denominator > 0,
        )
    return estimates


def compare_scores(
    base: np.ndarray,
    other: np.ndarray,
    runs: np.ndarray,
    base_threshold: float,
    other_threshold: float,
    *,
    bootstrap: int = 2000,
    rank_ci: bool = False,
) -> dict:
    """Сопоставить строки по ID и парно пересэмплировать прогоны."""
    ref_alarm = base > base_threshold
    alarm = other > other_threshold
    changed = ref_alarm != alarm
    abs_diff = np.abs(other - base)
    blocks = run_blocks(runs)
    ref_run = np.asarray([ref_alarm[block].any() for block in blocks])
    run = np.asarray([alarm[block].any() for block in blocks])
    flip_run = ref_run != run
    near = np.argsort(np.abs(base - base_threshold), kind="stable")[
        : max(1, int(np.ceil(len(base) * 0.05)))
    ]
    paired = np.random.default_rng(2026).integers(
        len(blocks), size=(bootstrap, len(blocks))
    )
    row = {
        "n_windows": len(base),
        "n_runs": len(blocks),
        "ref_threshold": base_threshold,
        "threshold": other_threshold,
        "mean_abs_diff": abs_diff.mean(),
        "max_abs_diff": abs_diff.max(),
        "median_abs_diff": np.median(abs_diff),
        "p95_abs_diff": np.quantile(abs_diff, 0.95),
        "spearman": float(spearmanr(base, other).statistic),
        "window_flip": changed.mean(),
        "run_flip": flip_run.mean(),
        "n_window_flips": int(changed.sum()),
        "n_run_flips": int(flip_run.sum()),
        "near_n": len(near),
        "near_flip": changed[near].mean(),
        "window_fpr": alarm.mean(),
        "run_far": run.mean(),
        "window_fpr_diff": alarm.mean() - ref_alarm.mean(),
        "run_far_diff": run.mean() - ref_run.mean(),
    }
    for name, vector in [
        ("window_flip", changed),
        ("window_fpr", alarm),
        ("window_fpr_diff", alarm.astype(int) - ref_alarm),
        ("mean_abs_diff", abs_diff),
    ]:
        confidence(row, name, bootstrap_means(vector, blocks, paired))
    for name, vector in [
        ("run_flip", flip_run),
        ("run_far", run),
        ("run_far_diff", run.astype(int) - ref_run),
    ]:
        confidence(row, name, vector[paired].mean(axis=1))
    if rank_ci:
        confidence(row, "spearman", bootstrap_spearman(base, other, blocks, paired))
    row["passes"] = bool(
        row["spearman"] >= CRITERIA["spearman_min"]
        and row["window_flip"] <= CRITERIA["window_flip_max"]
        and row["run_flip"] <= CRITERIA["run_flip_max"]
    )
    row["ci_uncertain"] = bool(
        row.get("spearman_lo", row["spearman"])
        < CRITERIA["spearman_min"]
        <= row.get("spearman_hi", row["spearman"])
        or row["window_flip_lo"] <= CRITERIA["window_flip_max"] < row["window_flip_hi"]
        or row["run_flip_lo"] <= CRITERIA["run_flip_max"] < row["run_flip_hi"]
    )
    return row


def report(out: Path, *, rank_ci: bool = False) -> dict[str, pd.DataFrame]:
    """Публиковать только завершённые блоки; незавершённые остаются в кэше."""
    meta = pd.read_csv(out / "data/dev.csv")
    out_reports = out / "reports"
    out_reports.mkdir(exist_ok=True)
    series = {}
    timing_rows, all_rows, batch_rows, context_rows, comparisons, score_frames = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for folder in sorted((out / "jobs").iterdir()):
        if not (folder / "signature.json").exists():
            continue
        signature = json.loads((folder / "signature.json").read_text(encoding="utf-8"))
        cfg = signature["config"].copy()
        mode = signature["mode"]
        effective_batch, shuffled = BATCH_MODES[mode]
        if mode not in {"B1", "B5"}:
            cfg["batch"] = effective_batch
        cfg["query_order"] = "перемешанный" if shuffled else "хронологический"
        info = json.loads((folder / "features.json").read_text(encoding="utf-8"))
        cal = load_packets(folder, "tune", 300)
        if signature["query_only"]:
            base_name = "joint_B1" if folder.name.startswith("joint_") else "batch_B1"
            cal = load_packets(out / "jobs" / base_name, "tune", 300)
        if cal is None:
            continue
        threshold = strict_threshold(cal[0])
        completed = []
        for n in STAGES:
            data = load_packets(folder, "dev", n * 60)
            if data is None:
                continue
            scores, times = data
            series[folder.name, n] = (scores, threshold)
            completed.append(n)
            runs = meta.simulation_run.to_numpy()[: len(scores)]
            summary = compare_scores(scores, scores, runs, threshold, threshold)
            all_rows.append(
                {
                    "job": folder.name,
                    "dev": n,
                    **cfg,
                    "n_context_runs": info["context_runs"],
                    "raw_features": info["n_raw_features"],
                    "variance": sum(info["explained_variance_ratio"]),
                    "cal_fpr": float((cal[0] > threshold).mean()),
                    **{
                        k: summary[k]
                        for k in [
                            "threshold",
                            "window_fpr",
                            "window_fpr_lo",
                            "window_fpr_hi",
                            "run_far",
                            "run_far_lo",
                            "run_far_hi",
                        ]
                    },
                }
            )
            started = load_packets(folder, "tune", 300)
            first = (started[1] if started is not None else times).iloc[0].seconds
            warm = times.iloc[1:]
            pca_time = (
                info["fit_timings_seconds"]["pca_fit_seconds"]
                + info["fit_timings_seconds"]["pca_transform_seconds"]
            )
            timing_rows.append(
                {
                    "job": folder.name,
                    "dev": n,
                    **cfg,
                    "features_seconds": info["fit_total"]["seconds"] - pca_time,
                    "pca_seconds": pca_time,
                    "dev_transform_4500_seconds": info["transform"]["dev"]["seconds"],
                    "context_fit_seconds": json.loads(
                        (folder / "context_fit.json").read_text(encoding="utf-8")
                    )["seconds"],
                    "first_score_seconds": first,
                    "warm_median_batch_seconds": warm.seconds.median(),
                    "dev_score_seconds": times.seconds.sum(),
                    "windows_per_second": len(scores) / times.seconds.sum(),
                    "amortized_seconds_per_window": times.seconds.sum() / len(scores),
                    "peak_rss_mib": times.sampled_peak_rss_mib.max(),
                    "peak_vram_mib": times.cuda_peak_allocated_mib.max(),
                }
            )
        if completed:
            scores, threshold = series[folder.name, max(completed)]
            score_frames.append(
                meta.iloc[: len(scores)][["simulation_run", "sample_end"]].assign(
                    job=folder.name, score=scores, alarm=scores > threshold
                )
            )

    def compare_group(
        output: list,
        names: list[str],
        factor: str,
        *,
        same_threshold: bool = False,
        pairwise: bool = False,
    ) -> None:
        pairs = (
            combinations(names, 2)
            if pairwise
            else ((names[0], name) for name in names[1:])
        )
        for a, b in pairs:
            for n in STAGES:
                if (a, n) not in series or (b, n) not in series:
                    continue
                x, t = series[a, n]
                y, u = series[b, n]
                stats = compare_scores(
                    x,
                    y,
                    meta.simulation_run.to_numpy()[: len(x)],
                    t,
                    t if same_threshold else u,
                    rank_ci=rank_ci,
                )
                output.append(
                    {"factor": factor, "base": a, "other": b, "dev": n, **stats}
                )

    compare_group(
        batch_rows, [f"batch_B{i}" for i in range(1, 6)], "batch", same_threshold=True
    )
    compare_group(
        batch_rows,
        [f"joint_B{i}" for i in range(1, 6)],
        "joint_batch",
        same_threshold=True,
    )
    for scope in ("context", "refit", "joint_context"):
        for size in (100, 200, 500):
            names = [f"{scope}_{size}_{seed}" for seed in range(42, 45)]
            if scope == "context" and size == 100:
                names[0] = "batch_B1"
            compare_group(context_rows, names, f"{scope}_{size}", pairwise=True)
    for seed in range(42, 45):
        context_names = [f"context_{size}_{seed}" for size in (100, 200, 500)]
        if seed == 42:
            context_names[0] = "batch_B1"
        compare_group(context_rows, context_names, f"size_seed_{seed}", pairwise=True)
        permutation_names = [f"perm_{p}_{seed}" for p in (1, 3, 5)]
        if seed == 42:
            permutation_names[0] = "batch_B1"
        compare_group(
            comparisons, permutation_names, f"perm_count_seed_{seed}", pairwise=True
        )
    for factor, names in [
        ("representation", ["batch_B1", "factor_stats"]),
        ("pca_rocket", ["batch_B1", "pca_rocket_16", "pca_rocket_32"]),
        ("pca_stats", ["factor_stats", "pca_stats_16", "pca_stats_32"]),
        ("kernels", ["batch_B1", "kernels_1000"]),
    ]:
        compare_group(comparisons, names, factor)
    for p in (1, 3, 5):
        names = [f"perm_{p}_{s}" for s in range(42, 45)]
        if p == 1:
            names[0] = "batch_B1"
        compare_group(comparisons, names, f"perm_{p}", pairwise=True)
    tables = {
        "normal_metrics": pd.DataFrame(all_rows),
        "timings": pd.DataFrame(timing_rows),
        "batch_stability": pd.DataFrame(batch_rows),
        "context_stability": pd.DataFrame(context_rows),
        "factor_stability": pd.DataFrame(comparisons),
        "dev_scores": pd.concat(score_frames, ignore_index=True)
        if score_frames
        else pd.DataFrame(),
    }
    for name, frame in tables.items():
        frame.to_csv(out_reports / f"{name}.csv", index=False)
    return tables
