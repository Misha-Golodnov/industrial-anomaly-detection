"""Фиксация моделей и порогов E1-E6 до доступа к официальному Test."""

from __future__ import annotations

from dataclasses import fields
from functools import partial
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from threadpoolctl import threadpool_limits

from industrial_novelty.data.rocketpfn import _sha256
from industrial_novelty.data.schema import (
    ALL_CHANNELS,
    FAULT_ONSET_SAMPLE,
    SAMPLE_PERIOD_MINUTES,
)
from industrial_novelty.eval.rocketpfn_context_stability import array_sha, read_json
from industrial_novelty.eval.rocketpfn_pilot import (
    CHECKPOINT_SHA256,
    environment_report,
    measure,
)
from industrial_novelty.eval.rocketpfn_validation import (
    Config,
    ValidationContext,
    strict_threshold,
    window_ids,
    write_json,
)
from industrial_novelty.eval.rocketpfn_validation_stages import (
    configure_validation_runtime,
)

ALPHA = 0.01
SEED = 42
BATCH = 128
THREADS = 2
ONSET_SOURCE = "https://doi.org/10.7910/DVN/6C3JR1"
SOURCE_NAMES = ("TEP_FaultFree_Testing", "TEP_Faulty_Testing")
METHODS = {
    "E1": ("stats", "IF", False),
    "E2": ("stats", "OCSVM", False),
    "E3": ("stats", "TabPFN", False),
    "E4": ("rocket", "IF", False),
    "E5": ("rocket", "OCSVM", False),
    "E6": ("rocket", "TabPFN", False),
    "E1-full": ("stats", "IF", True),
    "E2-full": ("stats", "OCSVM", True),
    "E4-full": ("rocket", "IF", True),
    "E5-full": ("rocket", "OCSVM", True),
}
CONFIRMATION_RULES = {
    "T1": (1, 1),
    "T2": (2, 2),
    "T3": (3, 3),
    "T4": (2, 3),
    "T5": (3, 5),
}
COMPARISONS = {
    "E4-E1": {"E4": 1, "E1": -1},
    "E5-E2": {"E5": 1, "E2": -1},
    "E6-E3": {"E6": 1, "E3": -1},
    "E3-E1": {"E3": 1, "E1": -1},
    "E3-E2": {"E3": 1, "E2": -1},
    "E6-E4": {"E6": 1, "E4": -1},
    "E6-E5": {"E6": 1, "E5": -1},
    "E6-E1": {"E6": 1, "E1": -1},
    "E6-E2": {"E6": 1, "E2": -1},
    "IF interaction": {"E6": 1, "E4": -1, "E3": -1, "E1": 1},
    "SVM interaction": {"E6": 1, "E5": -1, "E3": -1, "E2": 1},
    "E3-E1-full": {"E3": 1, "E1-full": -1},
    "E3-E2-full": {"E3": 1, "E2-full": -1},
    "E6-E4-full": {"E6": 1, "E4-full": -1},
    "E6-E5-full": {"E6": 1, "E5-full": -1},
}


def previous_paths(root: Path) -> tuple[Path, Path, Path]:
    local = root / "data/processed/rocketpfn_pilot"
    return (
        root / "results/rocketpfn_tep_context_stability",
        local / "context_stability_cache",
        local / "checkpoints/tabpfn-v2-regressor.ckpt",
    )


def load_bundle(root: Path, kind: str) -> dict:
    old, _, _ = previous_paths(root)
    path = old / f"frozen_{kind}.joblib"
    frozen = read_json(old / "frozen_configuration.json")
    if _sha256(path) != frozen["artifacts"][path.name]:
        raise ValueError(f"Изменилось сохранённое преобразование {kind}.")
    return joblib.load(path)


def project(bundle: dict, windows: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(
        bundle["feature_transform"].transform(windows)[:, : bundle["active_components"]]
    )


def detector_parameters(detector: str, n: int) -> dict:
    if detector == "IF":
        return {
            "n_estimators": 200,
            "max_samples": min(256, n),
            "random_state": SEED,
            "n_jobs": 1,
        }
    if detector == "OCSVM":
        return {"kernel": "rbf", "nu": 0.05, "gamma": "scale"}
    return {
        "version": "v2",
        "n_permutations": 1,
        "n_estimators": 1,
        "batch": BATCH,
        "detector_seed": SEED,
        "regressor_seed": SEED,
    }


def classic_score(model: IsolationForest | OneClassSVM, z: np.ndarray) -> np.ndarray:
    return -np.asarray(model.score_samples(z), dtype=np.float64)


def normal_rates(score: np.ndarray, threshold: float, runs: pd.Series) -> dict:
    alarm = score > threshold
    run_alarm = pd.Series(alarm).groupby(runs.to_numpy(), sort=False).any()
    return {
        "window_fpr": float(alarm.mean()),
        "run_far": float(run_alarm.mean()),
        "n_alarms": int(alarm.sum()),
        "n_windows": len(score),
        "n_runs": len(run_alarm),
    }


def _normal_inputs(root: Path) -> tuple[dict, dict, Path, dict[str, pd.DataFrame]]:
    old, cache, checkpoint = previous_paths(root)
    frozen_path = old / "frozen_configuration.json"
    frozen = read_json(frozen_path)
    cal = read_json(old / "calibrated_thresholds.json")
    if (
        frozen["status"] != "experimental_fallback"
        or frozen["decision"] != "score > threshold"
        or cal["configuration_sha256"] != _sha256(frozen_path)
        or cal["decision"] != frozen["decision"]
        or cal["target_fpr"] != ALPHA
        or frozen["target_fpr"] != ALPHA
        or frozen["checkpoint_sha256"] != CHECKPOINT_SHA256
        or _sha256(checkpoint) != CHECKPOINT_SHA256
    ):
        raise ValueError(
            "Конфигурация, калибровка и checkpoint предыдущего этапа не согласованы."
        )
    expected = {
        "selection": "random",
        "n_context": 200,
        "context_seed": SEED,
        "kernel_seed": SEED,
        "detector_seed": SEED,
        "regressor_seed": SEED,
        "pca": 8,
        "kernels": 100,
        "permutations": 1,
        "batch": BATCH,
        "refit_features": False,
    }
    differences = {
        k: (v, frozen["configuration"].get(k))
        for k, v in expected.items()
        if frozen["configuration"].get(k) != v
    }
    if differences:
        raise ValueError(
            f"Расхождение задания и артефакта (ожидалось, сохранено): {differences}"
        )
    audit = read_json(cache / "data/data.json")
    sets = {k: set(v) for k, v in audit["roles"].items()}
    if (
        {k: len(v) for k, v in sets.items()}
        != {"train": 300, "dev": 75, "calibration": 62, "test": 63}
        or len(set.union(*sets.values())) != 500
        or audit["roles"]["train"] != frozen["train_run_ids"]
        or frozen["train_fit_windows"] != 18000
        or tuple(audit["channels"]) != ALL_CHANNELS
        or audit["window"] != 24
        or audit["stride"] != 8
        or _sha256(root / "data/raw/TEP_FaultFree_Training.RData")
        != audit["source_sha256"]
    ):
        raise ValueError("Разбиение, сетка или источник Train отличаются.")
    if (
        sets["calibration"] - set(audit["preliminary_calibration"])
        != set(frozen["calibration_run_ids"])
        or len(audit["preliminary_calibration"]) != 5
        or len(frozen["calibration_run_ids"]) != 57
    ):
        raise ValueError("Предварительная и окончательная калибровки не разделены.")
    meta = {}
    roles = {
        "train": audit["roles"]["train"],
        "tune": audit["preliminary_calibration"],
        "final": frozen["calibration_run_ids"],
    }
    for role, ids in roles.items():
        table = pd.read_csv(cache / f"data/{role}.csv")
        if (
            list(table.simulation_run.unique()) != ids
            or not table.label.eq(0).all()
            or table.fault_number.ne(0).any()
            or table.duplicated(["simulation_run", "sample_end"]).any()
            or not table.groupby("simulation_run").size().eq(60).all()
        ):
            raise ValueError(
                f"Паспорт {role} не соответствует сохранённым нормальным окнам."
            )
        meta[role] = table
    if (
        window_ids(meta["train"].iloc[frozen["context_indices"]])
        != frozen["context_window_ids"]
    ):
        raise ValueError("Контекст не совпадает с исходными Train-окнами.")
    return frozen, cal, cache, meta


def prepare_protocol(root: Path, results: Path, cache: Path) -> dict:
    """Выполнить проверку на норме, обучить класcические модели и запечатать протокол."""
    path = results / "protocol.json"
    if path.exists():
        return require_protocol(root, results)
    import torch

    configure_validation_runtime(root, cache / "runtime")
    torch.set_num_threads(THREADS)
    results.mkdir(parents=True, exist_ok=True)
    models_dir = results / "detectors"
    models_dir.mkdir(exist_ok=True)
    old, _, checkpoint = previous_paths(root)
    frozen, old_cal, normal, meta = _normal_inputs(root)
    env = environment_report() | {"device": "cpu", "threads": THREADS}
    expected_env = read_json(old / "environment.json")
    if (
        env["versions"] != expected_env["versions"]
        or expected_env["device"] != "cpu"
        or expected_env["threads"] != THREADS
    ):
        raise ValueError(
            "Среда отличается от среды сохранённой калибровки. Требуется отдельная проверка."
        )
    archived = pd.read_csv(old / "final_calibration_scores.csv")
    methods, calibration, smoke = {}, [], []
    for kind in ("stats", "rocket"):
        bundle = load_bundle(root, kind)
        transform = bundle["feature_transform"]
        if (
            bundle["active_components"] != 8
            or transform.n_fit_windows_ != 18000
            or transform.n_raw_features_ != {"stats": 312, "rocket": 200}[kind]
            or tuple(bundle["channel_scaler"].columns_) != ALL_CHANNELS
            or bundle["context_window_ids"] != frozen["context_window_ids"]
        ):
            raise ValueError(f"Представление {kind} отличается от протокола.")
        with threadpool_limits(limits=THREADS):
            train_raw = np.load(
                normal / "data/train.npy", mmap_mode="r", allow_pickle=False
            )
            final_raw = np.load(
                normal / "data/final.npy", mmap_mode="r", allow_pickle=False
            )
            train = project(bundle, train_raw)
            z_cal = project(bundle, final_raw)
        context = bundle["normal_context"]
        if (
            train.shape != (18000, 8)
            or z_cal.shape != (3420, 8)
            or not np.array_equal(train[frozen["context_indices"]], context)
        ):
            raise ValueError(f"Матрицы {kind} не совпадают с сохранённым контекстом.")
        cal_signature = read_json(normal / f"calibration_{kind}/signature.json")
        if cal_signature != {
            "frozen_sha256": old_cal["configuration_sha256"],
            "matrix_sha256": array_sha(z_cal),
            "context_sha256": array_sha(context),
        }:
            raise ValueError(f"Матрица окончательной калибровки {kind} изменилась.")
        saved = archived.loc[archived.representation.eq(kind)]
        official = next(r for r in old_cal["thresholds"] if r["representation"] == kind)
        threshold = official["threshold"]
        if (
            official["batch"] != BATCH
            or window_ids(saved) != window_ids(meta["final"])
            or not np.isclose(
                strict_threshold(saved.score.to_numpy()), threshold, rtol=0, atol=1e-12
            )
        ):
            raise ValueError(f"Порог {kind} не привязан к нужным окнам и пакетам.")
        cfg = Config(kind=kind, n_context=200, batch=BATCH)
        detector, fit = measure(
            partial(ValidationContext(checkpoint, cfg, "cpu").fit, context)
        )
        near_position = int(np.argmin(np.abs(saved.score.to_numpy() - threshold)))
        for packet_index in sorted({0, near_position // BATCH}):
            previous_packet = read_json(
                normal / f"calibration_{kind}/final_{packet_index:04d}.json"
            )
            first = packet_index * BATCH
            positions = list(range(first, min(first + BATCH, len(z_cal))))
            if previous_packet["positions"] != positions:
                raise ValueError(f"Границы калибровочного пакета {kind} изменились.")
            sample_score, timing = measure(partial(detector.score, z_cal[positions]))
            original = np.asarray(previous_packet["scores"])
            delta = np.abs(sample_score - original)
            changed = (sample_score > threshold) != (original > threshold)
            if delta.max() > 1e-4 or np.any(
                changed & (np.abs(original - threshold) > 1e-4)
            ):
                raise ValueError(
                    f"Существенное расхождение с сохранённой калибровкой {kind}."
                )
            smoke.append(
                {
                    "representation": kind,
                    "detector": "TabPFN",
                    "device": "cpu",
                    "score_direction": "-outliers",
                    "packet": packet_index,
                    "n_windows": len(positions),
                    "replayed_equal": bool(np.all(delta == 0)),
                    "max_abs_difference": float(delta.max()),
                    "mean_abs_difference": float(delta.mean()),
                    "spearman": float(spearmanr(sample_score, original).statistic),
                    "alarm_flip": float(changed.mean()),
                    **timing,
                }
            )
        if env["cuda_available"]:
            gpu = ValidationContext(checkpoint, cfg, "cuda").fit(context)
            y_gpu, gpu_time = measure(
                partial(gpu.score, z_cal[positions]), device="cuda"
            )
            diff = np.abs(y_gpu - sample_score)
            smoke.append(
                {
                    "representation": kind,
                    "detector": "TabPFN",
                    "device": "cuda",
                    "packet": packet_index,
                    "n_windows": len(positions),
                    "max_abs_difference": float(diff.max()),
                    "mean_abs_difference": float(diff.mean()),
                    "spearman": float(spearmanr(y_gpu, sample_score).statistic),
                    "alarm_flip": float(
                        ((y_gpu > threshold) != (sample_score > threshold)).mean()
                    ),
                    **gpu_time,
                }
            )
        for key, (family, algorithm, full) in METHODS.items():
            if family != kind:
                continue
            X = train if full else context
            params = detector_parameters(algorithm, len(X))
            model_path = None
            if algorithm == "TabPFN":
                selected_threshold = threshold
                rates = {
                    k: official[k]
                    for k in ("window_fpr", "run_far", "n_windows", "n_runs")
                }
                rates["n_alarms"] = official["n_window_alarms"]
                fit_runtime = fit
                calibration_runtime = official["score_seconds"]
            else:
                constructor = IsolationForest if algorithm == "IF" else OneClassSVM
                model, fit_runtime = measure(partial(constructor(**params).fit, X))
                estimates, timing_cal = measure(partial(classic_score, model, z_cal))
                if not np.allclose(
                    classic_score(model, z_cal[:BATCH]),
                    -model.score_samples(z_cal[:BATCH]),
                ):
                    raise ValueError(f"Ошибочное направление score у {key}.")
                selected_threshold = strict_threshold(estimates, ALPHA)
                rates = normal_rates(
                    estimates, selected_threshold, meta["final"].simulation_run
                )
                calibration_runtime = timing_cal["seconds"]
                model_path = models_dir / f"{key}.joblib"
                joblib.dump(model, model_path, compress=3)
                meta["final"][["simulation_run", "sample_end"]].assign(
                    score=estimates, alarm=estimates > selected_threshold
                ).to_csv(models_dir / f"{key}_calibration.csv", index=False)
            if rates["n_alarms"] > int(ALPHA * rates["n_windows"]):
                raise ValueError(f"Калибровочный бюджет превышен у {key}.")
            methods[key] = {
                "kind": kind,
                "algorithm": algorithm,
                "n_train": len(X),
                "parameters": params,
                "threshold": selected_threshold,
                "model_file": model_path.name if model_path else None,
                "model_sha256": _sha256(model_path) if model_path else None,
                "train_matrix_sha256": array_sha(X),
                "fit": fit_runtime,
                "calibration_seconds": calibration_runtime,
            }
            calibration.append(
                {"method": key, "threshold": selected_threshold, **rates}
            )
    protocol = {
        "study": "rocketpfn_tep",
        "source_names": SOURCE_NAMES,
        "configuration_status": "experimental_fallback",
        "configuration": frozen["configuration"],
        "previous_context_stability": frozen["dev75_selection"],
        "previous_frozen_sha256": old_cal["configuration_sha256"],
        "previous_thresholds_sha256": _sha256(old / "calibrated_thresholds.json"),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "feature_artifacts": frozen["artifacts"],
        "trained_transforms_windows": 18000,
        "train_run_ids": frozen["train_run_ids"],
        "context_window_ids": frozen["context_window_ids"],
        "calibration_run_ids": frozen["calibration_run_ids"],
        "normal_data_audit": read_json(normal / "data/data.json"),
        "method": methods,
        "window": 24,
        "stride": 8,
        "channels": ALL_CHANNELS,
        "fault_onset_sample": FAULT_ONSET_SAMPLE,
        "period_minutes": SAMPLE_PERIOD_MINUTES,
        "onset_reference": ONSET_SOURCE,
        "ordering": "source normal first, fault_number, simulation_run, sample_start",
        "tabpfn_batch": BATCH,
        "device": "cpu",
        "threads": THREADS,
        "threshold_rule": "score > threshold",
        "target_fpr": ALPHA,
        "labels": {
            "primary": "transition excluded; post-shutdown retained",
            "sensitivity": [
                "classify transition by end",
                "exclude wholly post-shutdown",
            ],
            "per_fault_negatives": "all official fault-free windows only",
        },
        "delay": "end of first active alarm at or after onset minus onset; pre-onset alarms never count; misses have no delay",
        "confirmation": CONFIRMATION_RULES,
        "confirmation_requires_full_history": True,
        "event": "start of each uninterrupted sequence of active confirmed alarms; reset at each run",
        "bootstrap": {
            "unit": "official source, fault and run",
            "stratified_by": "fault_number",
            "replicates": 2000,
            "seed": 2026,
            "confidence": 0.95,
            "paired": True,
            "formal_tests": False,
        },
        "primary": {
            "rule": "T1",
            "metric": "AP",
            "comparison": "E6-E4",
            "practical_ap_delta": 0.02,
        },
        "h4_operating_margin": "report tradeoffs; no acceptance margin supplied",
        "metrics": [
            "AP",
            "ROC-AUC",
            "precision",
            "recall",
            "f1",
            "fpr",
            "fnr",
            "specificity",
            "TP",
            "TN",
            "FP",
            "FN",
            "run_far",
            "fault_detection_rate",
            "delay",
        ],
        "contrast_weights": COMPARISONS,
        "hypotheses": {
            "H1": "ROCKET improves detection",
            "H2": "TabPFN improves detection at matched representation and training size",
            "H3": "combined method improves detection",
            "H4": "confirmation can reduce run-level false alarms at an acceptable sensitivity and delay tradeoff",
        },
    }
    pd.DataFrame(calibration).sort_values("method").to_csv(
        results / "calibration.csv", index=False
    )
    pd.DataFrame(smoke).to_csv(results / "normal_smoke.csv", index=False)
    write_json(results / "environment.json", env)
    write_json(path, protocol)
    return protocol


def require_protocol(root: Path, results: Path) -> dict:
    path = results / "protocol.json"
    if not path.exists():
        raise RuntimeError("Перед открытием Test выполните prepare.")
    protocol = read_json(path)
    old, _, checkpoint = previous_paths(root)
    checks = [
        (old / "frozen_configuration.json", protocol["previous_frozen_sha256"]),
        (old / "calibrated_thresholds.json", protocol["previous_thresholds_sha256"]),
        (checkpoint, protocol["checkpoint_sha256"]),
    ]
    checks.extend(
        (old / name, digest) for name, digest in protocol["feature_artifacts"].items()
    )
    checks.extend(
        (results / "detectors" / m["model_file"], m["model_sha256"])
        for m in protocol["method"].values()
        if m["model_file"]
    )
    if any(_sha256(file) != digest for file, digest in checks):
        raise ValueError("Входные артефакты после фиксации протокола изменились.")
    if (
        protocol["threshold_rule"] != "score > threshold"
        or protocol["device"] != "cpu"
        or protocol["tabpfn_batch"] != BATCH
    ):
        raise ValueError(
            "Несогласованные правила порога, устройства или пакетирования."
        )
    return protocol


def score_model(root: Path, results: Path, key: str, cfg: dict) -> Any:
    if cfg["algorithm"] != "TabPFN":
        return partial(
            classic_score, joblib.load(results / "detectors" / cfg["model_file"])
        )
    old, _, checkpoint = previous_paths(root)
    saved = read_json(old / "frozen_configuration.json")["configuration"]
    config = Config(
        **(
            {k: saved[k] for k in (f.name for f in fields(Config))}
            | {"kind": cfg["kind"]}
        )
    )
    model = ValidationContext(checkpoint, config, "cpu").fit(
        load_bundle(root, cfg["kind"])["normal_context"]
    )
    return model.score
