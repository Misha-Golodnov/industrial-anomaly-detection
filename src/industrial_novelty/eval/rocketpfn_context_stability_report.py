"""Проверка исторических результатов и парные сравнения контекстов."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from industrial_novelty.eval.rocketpfn_context_stability import (
    ContextConfig,
    ContextStudy,
    previous_cache,
    read_json,
    study_job_name,
)
from industrial_novelty.eval.rocketpfn_validation import (
    ALPHA,
    CRITERIA,
    Config,
    batch_order,
    strict_threshold,
    window_ids,
)
from industrial_novelty.eval.rocketpfn_validation_report import (
    bootstrap_means,
    compare_scores,
    confidence,
    load_packets,
    run_blocks,
)


@dataclass
class ContextScores:
    config: ContextConfig
    score: np.ndarray
    threshold: float
    tune_fpr: float
    seconds: float
    peak_rss_mib: float
    features: dict
    selection: dict
    job: str


def load_scores(
    study: ContextStudy, cfg: ContextConfig, dev: int, *, fit: str = "A3"
) -> ContextScores:
    """Исторический кэш разрешён только при совпадении условий сравнения."""
    _, selection = study.selection(cfg)
    if fit == "A3":
        name = study_job_name(cfg)
        folder = study.jobs / name
    else:
        name = f"{'refit' if fit == 'A2' else 'context'}_{cfg.n_context}_{cfg.context_seed}"
        if fit == "A1" and cfg.n_context == 100 and cfg.context_seed == 42:
            name = "batch_B1"
        folder = previous_cache(study.root) / "jobs" / name
        old = read_json(folder / "signature.json")
        expected = json.loads(json.dumps(study.fingerprint))
        expected.pop("context_study_code")
        old_config = replace(
            Config(),
            n_context=cfg.n_context,
            context_seed=cfg.context_seed,
            refit_features=fit == "A2",
        )
        if (
            any(old.get(k) != v for k, v in expected.items())
            or old["config"] != asdict(old_config)
            or old["mode"] != "B1"
            or old["query_only"]
            or old["slices"] != [0, 1200, 3000, 4500]
        ):
            raise ValueError(f"Исторический эксперимент {name} имеет другие условия.")
    information = read_json(folder / "features.json")
    if information["context_window_ids"] != selection["window_ids"]:
        raise ValueError(f"Идентификаторы контекста {name} отличаются.")
    if fit != "A3":
        fit_positions = (
            study.contexts[42][:100] if fit == "A1" else selection["indices"]
        )
        if information["fit_window_ids"] != window_ids(
            study.meta["train"].iloc[fit_positions]
        ):
            raise ValueError(f"Объём или состав подгонки {name} отличаются.")
        for role, count in (("tune", 300), ("dev", dev * 60)):
            order, sizes = batch_order(np.arange(count), "B1", 64)
            start = 0
            for block, length in enumerate(sizes):
                path = folder / f"{role}_{block:04d}.json"
                if (
                    read_json(path)["positions"]
                    != order[start : start + length].tolist()
                ):
                    raise ValueError(
                        f"Исторический пакет {name}/{path.name} имеет другой порядок."
                    )
                start += length
    tune = load_packets(folder, "tune", 300)
    results = load_packets(folder, "dev", dev * 60)
    if tune is None or results is None:
        raise ValueError(f"Нет полного кэша {name} на Dev{dev}.")
    threshold = strict_threshold(tune[0])
    scores, timing = results
    return ContextScores(
        cfg,
        scores,
        threshold,
        float((tune[0] > threshold).mean()),
        float(timing.seconds.sum()),
        float(timing.sampled_peak_rss_mib.max()),
        information,
        selection,
        name,
    )


def normal_metrics(run_ids: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """Оконная FPR и доля прогонов с тревогой при фиксированном пороге."""
    alarm = score > threshold
    blocks = run_blocks(run_ids)
    run_alarm = np.asarray([alarm[block].any() for block in blocks])
    draw = np.random.default_rng(2026).integers(len(blocks), size=(2000, len(blocks)))
    record = {
        "n_windows": len(score),
        "n_runs": len(blocks),
        "n_window_alarms": int(alarm.sum()),
        "n_run_alarms": int(run_alarm.sum()),
        "threshold": threshold,
        "window_fpr": float(alarm.mean()),
        "run_far": float(run_alarm.mean()),
    }
    confidence(record, "window_fpr", bootstrap_means(alarm, blocks, draw))
    confidence(record, "run_far", run_alarm[draw].mean(axis=1))
    return record


def describe_group(
    study: ContextStudy,
    contexts: list[ContextScores],
    dev: int,
    phase: str,
    *,
    fit: str = "A3",
) -> tuple[list[dict], list[dict], dict]:
    cfg = contexts[0].config
    common = {
        "phase": phase,
        "features_fit": fit,
        "method": cfg.selection,
        "size": cfg.n_context,
        "dev": dev,
    }
    run_ids = study.meta["dev"].simulation_run.to_numpy()[: dev * 60]
    normal_rows = []
    for row in contexts:
        measures = normal_metrics(run_ids, row.score, row.threshold)
        normal_rows.append(
            {
                **common,
                "representation": row.config.kind,
                "job": row.job,
                "seed": row.config.context_seed,
                "calibration_fpr": row.tune_fpr,
                "train_runs_covered": row.selection["n_runs"],
                "nearest_distance_mean": row.selection["distance_mean"],
                "selection_seconds": row.selection["selection_timing"]["seconds"]
                if fit == "A3"
                else None,
                "variance_pca8": sum(row.features["explained_variance_ratio"][:8]),
                "feature_fit_seconds": row.features["fit_total"]["seconds"],
                "feature_fit_peak_rss_mib": row.features["fit_total"][
                    "sampled_peak_rss_mib"
                ],
                "score_seconds": row.seconds,
                "score_peak_rss_mib": row.peak_rss_mib,
                "windows_per_second": len(row.score) / row.seconds,
                "seconds_per_window": row.seconds / len(row.score),
                **measures,
            }
        )
    pairs = []
    for a, b in combinations(contexts, 2):
        a_ids = set(a.selection["indices"])
        b_ids = set(b.selection["indices"])
        statistics = compare_scores(
            a.score, b.score, run_ids, a.threshold, b.threshold, rank_ci=True
        )
        changed_runs = statistics["n_run_flips"]
        upper = (
            1.0
            if changed_runs == dev
            else float(beta.ppf(0.95, changed_runs + 1, dev - changed_runs))
        )
        pairs.append(
            {
                **common,
                "job_a": a.job,
                "job_b": b.job,
                "seed_a": a.config.context_seed,
                "seed_b": b.config.context_seed,
                "threshold_diff": b.threshold - a.threshold,
                "identical_context": a_ids == b_ids,
                "jaccard_context": len(a_ids & b_ids) / len(a_ids | b_ids),
                "exact_run_flip_upper_95": upper,
                **statistics,
            }
        )
    if not pairs:
        return normal_rows, pairs, {}
    rows = pd.DataFrame(pairs)
    normal = pd.DataFrame(normal_rows)
    worst_rho = float(rows.spearman.min())
    worst_window = float(rows.window_flip.max())
    worst_run = float(rows.run_flip.max())
    summary = {
        **common,
        "n_contexts": len(contexts),
        "pairs_evaluated": len(rows),
        "pairs_passed": int(rows.passes.sum()),
        "all_pairs_pass": bool(rows.passes.all()),
        "pairs_ci_uncertain": int(rows.ci_uncertain.sum()),
        "identical_pairs": int(rows.identical_context.sum()),
        "min_spearman": worst_rho,
        "median_spearman": float(rows.spearman.median()),
        "max_window_flip": worst_window,
        "max_run_flip": worst_run,
        "max_exact_run_flip_upper_95": float(rows.exact_run_flip_upper_95.max()),
        "max_jaccard_context": float(rows.jaccard_context.max()),
        "mean_window_fpr": float(normal.window_fpr.mean()),
        "mean_run_far": float(normal.run_far.mean()),
        "min_window_fpr": float(normal.window_fpr.min()),
        "max_window_fpr": float(normal.window_fpr.max()),
        "min_run_far": float(normal.run_far.min()),
        "max_run_far": float(normal.run_far.max()),
        "mean_train_runs_covered": float(normal.train_runs_covered.mean()),
        "mean_nearest_distance": float(normal.nearest_distance_mean.mean()),
        "mean_variance_pca8": float(normal.variance_pca8.mean()),
        "median_feature_fit_seconds": float(normal.feature_fit_seconds.median()),
        "max_score_rss_mib": float(normal.score_peak_rss_mib.max()),
        "mean_seconds_per_window": float(normal.seconds_per_window.mean()),
        "worst_normalized_deviation": max(
            (1 - worst_rho) / (1 - CRITERIA["spearman_min"]),
            worst_window / CRITERIA["window_flip_max"],
            worst_run / CRITERIA["run_flip_max"],
        ),
    }
    return normal_rows, pairs, summary


def rank_candidates(summaries: list[dict], repeats: int) -> list[dict]:
    """Использовать зарегистрированный порядок даже при отсутствии прошедших пар."""
    eligible = [
        r for r in summaries if r["n_contexts"] == repeats and r["identical_pairs"] == 0
    ]
    return sorted(
        eligible,
        key=lambda r: (
            not r["all_pairs_pass"],
            -r["pairs_passed"] / r["pairs_evaluated"],
            round(r["worst_normalized_deviation"], 2),
            -round(r["median_spearman"], 3),
            round(abs(r["mean_window_fpr"] - ALPHA), 4),
            r["mean_nearest_distance"],
            r["mean_seconds_per_window"],
            r["size"],
            r["method"],
        ),
    )


def write_table(directory: Path, name: str, rows: list[dict]) -> None:
    path = directory / f"{name}.csv"
    temp = path.with_suffix(".part")
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(path)
