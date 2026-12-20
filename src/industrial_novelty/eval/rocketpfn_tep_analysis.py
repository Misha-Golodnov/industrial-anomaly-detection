"""Оконные и прогонные метрики, подтверждение тревог и парный bootstrap."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from industrial_novelty.data.rocketpfn import _sha256
from industrial_novelty.eval.rocketpfn_context_stability import read_json
from industrial_novelty.eval.rocketpfn_tep_control import RunControl
from industrial_novelty.eval.rocketpfn_tep_protocol import (
    COMPARISONS,
    CONFIRMATION_RULES,
    METHODS,
    require_protocol,
)
from industrial_novelty.eval.rocketpfn_validation import write_json


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def window_metrics(
    label: np.ndarray, alarm: np.ndarray, score: np.ndarray | None = None
) -> dict:
    """Исключить -1 и сохранить неопределённые показатели как NaN."""
    if label.shape != alarm.shape or score is not None and score.shape != label.shape:
        raise ValueError("Метки, тревоги и оценки должны иметь одинаковые индексы.")
    positive = label == 1
    negative = label == 0
    tp, tn, fp, fn = (
        int(mask.sum())
        for mask in (
            positive & alarm,
            negative & ~alarm,
            negative & alarm,
            positive & ~alarm,
        )
    )
    record = {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n_normal": tn + fp,
        "n_fault": tp + fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "fpr": _ratio(fp, fp + tn),
        "fnr": _ratio(fn, fn + tp),
        "specificity": _ratio(tn, tn + fp),
        "prevalence": _ratio(tp + fn, tp + tn + fp + fn),
    }
    if score is not None:
        valid = positive | negative
        record["ap"] = (
            float(average_precision_score(label[valid], score[valid]))
            if (tp + fn) and (tn + fp)
            else np.nan
        )
        record["roc_auc"] = (
            float(roc_auc_score(label[valid], score[valid]))
            if (tp + fn) and (tn + fp)
            else np.nan
        )
    return record


def confirm_alarm(
    alarm: np.ndarray, run_index: np.ndarray, at_least: int, width: int
) -> np.ndarray:
    """Причинное правило с полной историей ширины width в том же прогоне."""
    if not 1 <= at_least <= width or alarm.shape != run_index.shape or alarm.ndim != 1:
        raise ValueError("Неверные параметры правила подтверждения.")
    if not len(alarm):
        return alarm.copy()
    x = np.arange(len(alarm))
    first = np.r_[True, run_index[1:] != run_index[:-1]]
    group_start = np.maximum.accumulate(np.where(first, x, 0))
    prefix = np.r_[0, np.cumsum(alarm, dtype=np.int64)]
    history_start = np.maximum(group_start, x - width + 1)
    return ((x - group_start + 1) >= width) & (
        (prefix[x + 1] - prefix[history_start]) >= at_least
    )


def event_starts(alarm: np.ndarray, group: np.ndarray) -> np.ndarray:
    previous_within_run = (
        np.r_[False, (group[1:] == group[:-1]) & alarm[:-1]] if len(alarm) else alarm
    )
    return alarm & ~previous_within_run


@dataclass
class Windows:
    label: np.ndarray
    label_end: np.ndarray
    run: np.ndarray
    fault: np.ndarray
    available: np.ndarray
    onset: np.ndarray

    @classmethod
    def from_meta(cls, meta: pd.DataFrame) -> Windows:
        return cls(
            *(
                meta[key].to_numpy()
                for key in (
                    "label",
                    "label_end",
                    "run_index",
                    "fault_number",
                    "sample_end",
                    "onset_sample",
                )
            )
        )


def run_records(
    w: Windows, catalogue: pd.DataFrame, alarm: np.ndarray, minutes: int
) -> pd.DataFrame:
    n = len(catalogue)
    starts = event_starts(alarm, w.run)
    pre_fault = (w.fault != 0) & (w.available < w.onset)
    post_fault = (w.fault != 0) & (w.available >= w.onset)
    detected_windows = post_fault & alarm
    delay = np.full(n, np.inf)
    first_detection = np.full(n, np.inf)
    np.minimum.at(
        delay, w.run[detected_windows], (w.available - w.onset)[detected_windows]
    )
    np.minimum.at(
        first_detection, w.run[detected_windows], w.available[detected_windows]
    )
    detected = np.isfinite(delay)
    delay[~detected] = np.nan
    first_detection[~detected] = np.nan
    false_starts = starts & ((w.fault == 0) | pre_fault)
    return catalogue[
        ["run_index", "source", "fault_number", "simulation_run", "windows"]
    ].assign(
        has_alarm=np.bincount(w.run[alarm], minlength=n) > 0,
        detected=detected,
        delay_samples=delay,
        delay_minutes=delay * minutes,
        first_detection_sample=first_detection,
        pre_fault_alarm=np.bincount(w.run[pre_fault & alarm], minlength=n) > 0,
        n_pre_fault_alarms=np.bincount(w.run[pre_fault & alarm], minlength=n),
        n_pre_fault_windows=np.bincount(w.run[pre_fault], minlength=n),
        false_alarm_events=np.bincount(w.run[false_starts], minlength=n),
    )


def summarize_runs(runs: pd.DataFrame) -> dict:
    normal = runs.loc[runs.fault_number.eq(0)]
    faulty = runs.loc[runs.fault_number.ne(0)]
    delay = faulty.delay_samples.dropna().to_numpy()
    delay_minutes = faulty.delay_minutes.dropna().to_numpy()
    result = {
        "normal_runs": len(normal),
        "fault_runs": len(faulty),
        "detected_runs": int(faulty.detected.sum()),
        "run_far": _ratio(normal.has_alarm.sum(), len(normal)),
        "fault_detection_rate": _ratio(faulty.detected.sum(), len(faulty)),
        "missed_run_fraction": _ratio((~faulty.detected).sum(), len(faulty)),
        "false_alarm_events": int(runs.false_alarm_events.sum()),
        "normal_false_alarm_events": int(normal.false_alarm_events.sum()),
        "pre_fault_false_alarm_events": int(faulty.false_alarm_events.sum()),
        "pre_fault_window_fpr": _ratio(
            faulty.n_pre_fault_alarms.sum(), faulty.n_pre_fault_windows.sum()
        ),
        "pre_fault_run_far": _ratio(faulty.pre_fault_alarm.sum(), len(faulty)),
    }
    for suffix, vector in (("samples", delay), ("minutes", delay_minutes)):
        result[f"delay_mean_{suffix}"] = float(vector.mean()) if len(vector) else np.nan
        for name, q in (
            ("median", 0.5),
            ("p25", 0.25),
            ("p75", 0.75),
            ("p90", 0.90),
            ("p95", 0.95),
        ):
            result[f"delay_{name}_{suffix}"] = (
                float(np.quantile(vector, q)) if len(vector) else np.nan
            )
        result[f"delay_iqr_{suffix}"] = (
            result[f"delay_p75_{suffix}"] - result[f"delay_p25_{suffix}"]
        )
    return result


def stratified_weights(
    fault: np.ndarray, repeats: int = 2000, seed: int = 2026
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = np.empty((repeats, len(fault)), dtype=np.int32)
    for fault_number in np.unique(fault):
        indices = np.flatnonzero(fault == fault_number)
        draws[:, indices] = rng.multinomial(
            len(indices), np.full(len(indices), 1 / len(indices)), size=repeats
        )
    return draws


@njit
def weighted_ranks(
    labels: np.ndarray,
    runs: np.ndarray,
    group_end: np.ndarray,
    weights: np.ndarray,
    positives: np.ndarray,
    negatives: np.ndarray,
) -> np.ndarray:
    """AP stepwise и ROC-AUC с половиной кредита за совпадающие score."""
    answer = np.full((len(weights), 2), np.nan)
    for j in range(len(weights)):
        if positives[j] == 0 or negatives[j] == 0:
            continue
        tp, fp, tied_tp, tied_fp = 0, 0, 0, 0
        ap, auc = 0.0, 0.0
        for i in range(len(labels)):
            w = weights[j, runs[i]]
            if labels[i] == 1:
                tied_tp += w
            else:
                tied_fp += w
            if group_end[i]:
                auc += tied_fp * (tp + tied_tp * 0.5)
                tp += tied_tp
                fp += tied_fp
                if tied_tp:
                    ap += tied_tp * tp / (tp + fp)
                tied_tp = tied_fp = 0
        answer[j, 0] = ap / positives[j]
        answer[j, 1] = auc / (positives[j] * negatives[j])
    return answer


def _weighted_fraction(
    weight: np.ndarray, numerator: np.ndarray, denominator: np.ndarray
) -> np.ndarray:
    base = weight @ denominator
    return np.divide(
        weight @ numerator, base, out=np.full(len(weight), np.nan), where=base > 0
    )


def _bootstrap_delay(weight: np.ndarray, delays: np.ndarray) -> np.ndarray:
    ordered = np.argsort(delays, kind="stable")[: np.isfinite(delays).sum()]
    result = np.full(len(weight), np.nan)
    for start in range(0, len(weight), 64):
        counts = weight[start : start + 64, ordered]
        for row, w in enumerate(counts):
            total = w.sum()
            if total:
                cumulative = np.cumsum(w)
                lo, hi = np.searchsorted(cumulative, [(total + 1) // 2, total // 2 + 1])
                result[start + row] = (delays[ordered[lo]] + delays[ordered[hi]]) / 2
    return result


def bootstrap_model(
    w: Windows,
    score: np.ndarray,
    alarm: np.ndarray,
    runs: pd.DataFrame,
    weights: np.ndarray,
    checkpoint: Path | None = None,
    control: RunControl | None = None,
) -> dict:
    keep = w.label >= 0
    order = np.flatnonzero(keep)[np.argsort(score[keep], kind="stable")[::-1]]
    labels = w.label[order]
    group_end = np.r_[score[order][1:] != score[order][:-1], True]
    sorted_runs = w.run[order]
    n = len(runs)
    pos = np.bincount(w.run[w.label == 1], minlength=n)
    neg = np.bincount(w.run[w.label == 0], minlength=n)
    positives, negatives = weights @ pos, weights @ neg
    blocks = []
    for start in range(0, len(weights), 64):
        stop = min(start + 64, len(weights))
        target = (
            checkpoint / f"ranks_{start:04}.npy" if checkpoint is not None else None
        )
        if target is not None and target.exists():
            block = np.load(target, allow_pickle=False)
            if block.shape != (stop - start, 2):
                raise ValueError("Сохранён неполный блок bootstrap.")
        else:
            if control is not None:
                control.check()
            block = weighted_ranks(
                labels,
                sorted_runs,
                group_end,
                weights[start:stop],
                positives[start:stop],
                negatives[start:stop],
            )
            if target is not None:
                temporary = target.with_suffix(".part")
                with temporary.open("wb") as handle:
                    np.save(handle, block, allow_pickle=False)
                temporary.replace(target)
            if control is not None:
                control.check()
        blocks.append(block)
    result = np.concatenate(blocks)
    return {
        "ap": result[:, 0],
        "roc_auc": result[:, 1],
        **bootstrap_alarms(w, alarm, runs, weights),
    }


def bootstrap_alarms(
    w: Windows, alarm: np.ndarray, runs: pd.DataFrame, weights: np.ndarray
) -> dict:
    n = len(runs)
    pos = np.bincount(w.run[w.label == 1], minlength=n)
    tp = np.bincount(w.run[(w.label == 1) & alarm], minlength=n)
    healthy = runs.fault_number.eq(0).to_numpy()
    return {
        "recall": _weighted_fraction(weights, tp, pos),
        "run_far": _weighted_fraction(
            weights,
            (healthy & runs.has_alarm).to_numpy(dtype=np.int64),
            healthy.astype(np.int64),
        ),
        "fault_detection_rate": _weighted_fraction(
            weights, runs.detected.to_numpy(dtype=np.int64), (~healthy).astype(np.int64)
        ),
        "delay_median_minutes": _bootstrap_delay(
            weights, runs.delay_minutes.to_numpy()
        ),
    }


def _interval(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    return {
        "lo95": float(np.quantile(finite, 0.025)) if len(finite) else np.nan,
        "hi95": float(np.quantile(finite, 0.975)) if len(finite) else np.nan,
        "one_sided_lower95": float(np.quantile(finite, 0.05))
        if len(finite)
        else np.nan,
        "valid_repeats": len(finite),
    }


def _curve_records(
    key: str, label: np.ndarray, score: np.ndarray
) -> list[pd.DataFrame]:
    mask = label >= 0
    p, r, _ = precision_recall_curve(label[mask], score[mask])
    fpr, tpr, _ = roc_curve(label[mask], score[mask])
    return [
        pd.DataFrame({"method": key, "curve": name, "x": x[idx], "y": y[idx]})
        for name, x, y in (("PR", r, p), ("ROC", fpr, tpr))
        for idx in [np.unique(np.linspace(0, len(x) - 1, min(2000, len(x)), dtype=int))]
    ]


def analyze(
    root: Path, shared: Path, results: Path, cache: Path, mode: str, control: RunControl
) -> dict:
    """Рассчитать только фактические показатели полностью сохранённых методов."""
    protocol = require_protocol(root, shared)
    expected = [key for key in METHODS if mode == "full" or not key.endswith("-full")]
    keys = [
        key for key in expected if (results / "scores" / key / "complete.json").exists()
    ]
    if not keys:
        raise RuntimeError("Нет завершённых файлов оценок.")
    runs = pd.read_csv(results / "test_runs.csv")
    meta = pd.read_csv(cache / "test_window_meta.csv")
    feature_manifest = read_json(cache / "feature_manifest.json")
    if (
        not np.array_equal(meta.window_id, np.arange(len(meta)))
        or _sha256(cache / "test_window_meta.csv")
        != feature_manifest["files"]["test_window_meta.csv"]
    ):
        raise ValueError("Изменился общий паспорт тестовых окон.")
    w = Windows.from_meta(meta)
    complete = keys == expected
    repeats = 20 if mode == "smoke" else protocol["bootstrap"]["replicates"]
    draw = (
        stratified_weights(
            runs.fault_number.to_numpy(), repeats, protocol["bootstrap"]["seed"]
        )
        if complete
        else None
    )
    main, faults, rules, sensitivity, curves, times, intervals, differences, rule_ci = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    replicates, points = {}, {}
    common_normal = w.fault == 0
    minutes = protocol["period_minutes"]
    timing_rows = pd.read_csv(results / "feature_efficiency.csv")
    for key in keys:
        control.check()
        cfg = protocol["method"][key]
        file = cache / f"score_{key}.npy"
        manifest = read_json(results / "scores" / key / "complete.json")
        if (
            manifest["signature"]["protocol_sha256"]
            != _sha256(shared / "protocol.json")
            or manifest["signature"]["meta_sha256"]
            != feature_manifest["files"]["test_window_meta.csv"]
            or manifest["score_sha256"] != _sha256(file)
            or manifest["threshold"] != cfg["threshold"]
        ):
            raise ValueError(f"Оценки {key} относятся к другой выборке или порогу.")
        score = np.load(file, mmap_mode="r", allow_pickle=False)
        if score.shape != w.label.shape or not np.isfinite(score).all():
            raise ValueError(f"Массив {key} неполный или некорректный.")
        alarm = score > cfg["threshold"]
        base_runs = run_records(w, runs, alarm, minutes)
        base = {
            "method": key,
            **window_metrics(w.label, alarm, score),
            **summarize_runs(base_runs),
            "inference_seconds": manifest["score_seconds"],
        }
        main.append(base)
        points[key] = base
        curves.extend(_curve_records(key, w.label, score))
        base_runs.to_csv(results / f"runs_{key}.csv.gz", index=False)
        for fault in np.unique(w.fault[w.fault != 0]):
            for_fault = w.fault == fault
            subset = common_normal | (for_fault & (w.label == 1))
            fault_runs = base_runs.loc[base_runs.fault_number.eq(fault)]
            faults.append(
                {
                    "method": key,
                    "fault_number": fault,
                    "n_pre_fault_windows": int(np.sum(for_fault & (w.label == 0))),
                    **window_metrics(w.label[subset], alarm[subset], score[subset]),
                    **summarize_runs(fault_runs),
                }
            )
        without_shutdown = w.label.copy()
        without_shutdown[meta.post_shutdown.to_numpy(dtype=bool)] = -1
        for policy, label in (
            ("transition_by_end", w.label_end),
            ("without_post_shutdown", without_shutdown),
        ):
            sensitivity.append(
                {"method": key, "policy": policy, **window_metrics(label, alarm, score)}
            )
        feature_cost = timing_rows.loc[timing_rows.kind.eq(cfg["kind"])]
        transform_time = read_json(
            root
            / "results/rocketpfn_tep_context_stability"
            / f"space_{cfg['kind']}.json"
        )["fit_total"]
        times.append(
            {
                "method": key,
                "device": "cpu",
                "feature_seconds_shared": float(feature_cost.seconds.sum()),
                "feature_fit_seconds_previous": transform_time["seconds"],
                "detector_fit_seconds": cfg["fit"]["seconds"],
                "score_seconds": manifest["score_seconds"],
                "feature_plus_score_seconds": float(feature_cost.seconds.sum())
                + manifest["score_seconds"],
                "windows_per_second": manifest["windows_per_second"],
                "seconds_per_window": manifest["seconds_per_window"],
                "peak_rss_mib": max(
                    manifest["peak_rss_mib"],
                    float(feature_cost.sampled_peak_rss_mib.max()),
                ),
                "peak_vram_mib": None,
            }
        )
        if draw is not None:
            boot_key = f"{manifest['score_sha256']}_{_sha256(Path(__file__))}_{repeats}_{protocol['bootstrap']['seed']}"
            checkpoint = (
                cache
                / "bootstrap"
                / key
                / hashlib.sha256(boot_key.encode()).hexdigest()[:32]
            )
            checkpoint.mkdir(parents=True, exist_ok=True)
            replicates[key] = bootstrap_model(
                w, score, alarm, base_runs, draw, checkpoint, control
            )
            intervals.extend(
                {"method": key, "metric": m, "estimate": base[m], **_interval(samples)}
                for m, samples in replicates[key].items()
            )
        if key.endswith("-full"):
            continue
        for rule, (required, width) in CONFIRMATION_RULES.items():
            active = confirm_alarm(alarm, w.run, required, width)
            details = (
                base_runs if rule == "T1" else run_records(w, runs, active, minutes)
            )
            row = {
                "method": key,
                "rule": rule,
                **window_metrics(w.label, active),
                **summarize_runs(details),
            }
            rules.append(row)
            if draw is not None and rule != "T1":
                sampled = bootstrap_alarms(w, active, details, draw)
                for metric, values in sampled.items():
                    rule_ci.append(
                        {
                            "method": key,
                            "rule": rule,
                            "metric": metric,
                            "difference": row[metric] - base[metric],
                            **_interval(values - replicates[key][metric]),
                        }
                    )
    for name, contrast in COMPARISONS.items():
        if not all(key in points for key in contrast):
            continue
        for metric in (
            ("ap",)
            if "interaction" in name
            else ("ap", "roc_auc", "recall", "run_far", "fault_detection_rate")
        ):
            point = sum(wt * points[key][metric] for key, wt in contrast.items())
            ci = (
                _interval(
                    sum(wt * replicates[key][metric] for key, wt in contrast.items())
                )
                if complete
                else {}
            )
            differences.append(
                {"contrast": name, "metric": metric, "difference": point, **ci}
            )
    tables = pd.DataFrame(main)
    tables.loc[~tables.method.str.endswith("-full")].to_csv(
        results / "main_metrics.csv", index=False
    )
    tables.loc[
        tables.method.str.endswith("-full") | tables.method.isin(["E3", "E6"])
    ].to_csv(results / "full_train_comparison.csv", index=False)
    per_fault = pd.DataFrame(faults)
    if len(per_fault):
        columns = [
            "ap",
            "roc_auc",
            "precision",
            "recall",
            "f1",
            "fault_detection_rate",
            "delay_median_minutes",
        ]
        per_fault.groupby("method")[columns].mean().reset_index().to_csv(
            results / "macro_fault_metrics.csv", index=False
        )
    for name, values in {
        "per_fault": faults,
        "confirmation_metrics": rules,
        "label_sensitivity": sensitivity,
        "efficiency": times,
        "confidence_intervals": intervals,
        "paired_contrasts": differences,
        "confirmation_contrasts": rule_ci,
    }.items():
        pd.DataFrame(values).to_csv(results / f"{name}.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(results / "curves.csv", index=False)
    if complete:
        np.savez_compressed(
            results / "bootstrap_draw_metrics.npz",
            **{f"{m}__{k}": v for m, ms in replicates.items() for k, v in ms.items()},
        )
    status = {
        "mode": mode,
        "available_methods": keys,
        "complete": complete,
        "windows": len(meta),
        "bootstrap_repeats": len(draw) if draw is not None else 0,
    }
    write_json(results / "analysis_status.json", status)
    return status
