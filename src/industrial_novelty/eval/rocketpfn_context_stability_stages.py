"""Последовательность исследований A, B и C и окончательная калибровка."""

from __future__ import annotations

from dataclasses import asdict, replace
from functools import partial
from itertools import product
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from industrial_novelty.data.loading import load_tep_file
from industrial_novelty.data.rocketpfn import _sha256
from industrial_novelty.data.scaling import ChannelScaler
from industrial_novelty.data.schema import ALL_CHANNELS
from industrial_novelty.eval.rocketpfn_context_stability import (
    FINAL_SEEDS,
    METHODS,
    PRELIMINARY_SEEDS,
    SIZES,
    ContextConfig,
    ContextStudy,
    array_sha,
    read_json,
    study_job_name,
)
from industrial_novelty.eval.rocketpfn_context_stability_report import (
    describe_group,
    load_scores,
    normal_metrics,
    rank_candidates,
    write_table,
)
from industrial_novelty.eval.rocketpfn_pilot import CHECKPOINT_SHA256, measure
from industrial_novelty.eval.rocketpfn_validation import (
    ALPHA,
    CRITERIA,
    BudgetExceeded,
    ValidationContext,
    prepare_data,
    strict_threshold,
    write_json,
)
from industrial_novelty.eval.rocketpfn_validation_report import (
    compare_scores,
    load_packets,
)


def run_preliminary(study: ContextStudy) -> None:
    """Выполнить 27 вариантов. Девять balanced общие для A3 и B2."""
    status_path = study.output / "preliminary_status.json"
    status = read_json(status_path) if status_path.exists() else {}
    for method, size, seed in product(
        ("balanced", "random", "cluster"), SIZES, PRELIMINARY_SEEDS
    ):
        cfg = ContextConfig(selection=method, n_context=size, context_seed=seed)
        name = study_job_name(cfg)
        study.job(name, cfg, n_dev=20)
        status[name] = {"status": "ok", "dev": 20}
        write_json(status_path, status)


def preliminary_tables(study: ContextStudy) -> list[dict]:
    """Сопоставить новый полный fit с историческими A1 и A2."""
    normal_rows, pairs, summaries = [], [], []
    groups = [("A3", method, size) for method, size in product(METHODS, SIZES)]
    groups += [(fit, "balanced", size) for fit, size in product(("A1", "A2"), SIZES)]
    for fit, method, size in groups:
        contexts = [
            load_scores(
                study,
                ContextConfig(selection=method, n_context=size, context_seed=seed),
                20,
                fit=fit,
            )
            for seed in PRELIMINARY_SEEDS
        ]
        phase = (
            "A_and_B"
            if fit == "A3" and method == "balanced"
            else ("B" if fit == "A3" else "A")
        )
        scores, compared, group = describe_group(study, contexts, 20, phase, fit=fit)
        normal_rows.extend(scores)
        pairs.extend(compared)
        summaries.append(group)
    for key, records in {
        "preliminary_metrics": normal_rows,
        "preliminary_pairs": pairs,
        "preliminary_groups": summaries,
    }.items():
        write_table(study.output, key, records)
    a = [r for r in summaries if r["method"] == "balanced"]
    write_table(study.output, "experiment_a", a)
    b = [r for r in summaries if r["features_fit"] == "A3"]
    write_table(study.output, "experiment_b", b)
    candidates = rank_candidates(b, len(PRELIMINARY_SEEDS))[:2]
    if not candidates:
        raise ValueError(
            "Предварительный этап не дал завершённых различных контекстов."
        )
    write_json(
        study.output / "preliminary_selection.json",
        {"candidates": candidates, "dev_used": 20},
    )
    return candidates


def run_finalists(study: ContextStudy, candidates: list[dict]) -> dict:
    """Добавить два отбора и оценить все десять пар на каждом объёме Dev."""
    for row, seed in product(candidates, FINAL_SEEDS):
        cfg = ContextConfig(
            selection=row["method"], n_context=row["size"], context_seed=seed
        )
        study.job(study_job_name(cfg), cfg, n_dev=75)
    normal_rows, pairs, summaries = [], [], []
    for row, n in product(candidates, (20, 50, 75)):
        contexts = [
            load_scores(
                study,
                ContextConfig(
                    selection=row["method"], n_context=row["size"], context_seed=seed
                ),
                n,
            )
            for seed in FINAL_SEEDS
        ]
        scores, compared, group = describe_group(study, contexts, n, "C")
        normal_rows.extend(scores)
        pairs.extend(compared)
        summaries.append(group)
    for key, rows in {
        "finalist_metrics": normal_rows,
        "finalist_pairs": pairs,
        "finalist_groups": summaries,
    }.items():
        write_table(study.output, key, rows)
    ranked = rank_candidates([r for r in summaries if r["dev"] == 75], len(FINAL_SEEDS))
    if not ranked:
        raise ValueError(
            "Для заключительного сравнения нужны пять различных контекстов."
        )
    selected = ranked[0]
    write_json(
        study.output / "finalist_selection.json",
        {"selected": selected, "ranking": ranked},
    )
    return selected


def check_batch(study: ContextStudy, cfg: ContextConfig) -> ContextConfig:
    """Сравнить 64 и 128 на одном контексте и одном предварительном пороге."""
    alternate = replace(cfg, batch=128)
    base = load_scores(study, cfg, 75)
    study.job(study_job_name(alternate), alternate, n_dev=75, query_only=True)
    compared = load_packets(study.jobs / study_job_name(alternate), "dev", 4500)
    if compared is None:
        raise RuntimeError("Расчёт пакетами по 128 не завершён.")
    scores, timing = compared
    seconds = float(timing.seconds.sum())
    row = compare_scores(
        base.score,
        scores,
        study.meta["dev"].simulation_run.to_numpy(),
        base.threshold,
        base.threshold,
        rank_ci=True,
    )
    chosen = (
        alternate
        if row["passes"] and not row["ci_uncertain"] and seconds < base.seconds
        else cfg
    )
    write_table(
        study.output,
        "batch_comparison",
        [
            {
                "batch": alternate.batch,
                "base_batch": cfg.batch,
                "seconds_64": base.seconds,
                "seconds_128": seconds,
                "selected_batch": chosen.batch,
                **row,
            }
        ],
    )
    chosen_job = study_job_name(chosen)
    packet_path = study.jobs / chosen_job / "dev_0000.json"
    packet = read_json(packet_path)
    repeat_path = study.output / "exact_repeat.json"
    if repeat_path.exists():
        saved = read_json(repeat_path)
        if saved["job"] != chosen_job or saved["reference_sha256"] != _sha256(
            packet_path
        ):
            raise ValueError("Изменился исходный пакет для проверки повтора.")
        return chosen
    context, matrices, _ = study.matrices(chosen)
    if perf_counter() > study.deadline:
        raise BudgetExceeded("Истёк бюджет перед точным повтором пакета.")
    detector = ValidationContext(study.checkpoint, chosen, study.device).fit(context)
    repeated, repeat_timing = measure(
        partial(detector.score, matrices["dev"][packet["positions"]]),
        device=study.device,
    )
    delta = np.abs(repeated - np.asarray(packet["scores"]))
    write_json(
        repeat_path,
        {
            "n_windows": len(delta),
            "same_scores": bool(np.all(delta == 0)),
            "max_absolute_difference": float(delta.max()),
            "positions": packet["positions"],
            "job": chosen_job,
            "reference_sha256": _sha256(packet_path),
            **repeat_timing,
        },
    )
    return chosen


def check_stats(study: ContextStudy, cfg: ContextConfig) -> None:
    """Одна проверка E3 на тех же ID Train-окон без повторного перебора."""
    stats = replace(cfg, kind="stats")
    study.job(study_job_name(stats), stats, n_dev=75)
    row = load_scores(study, stats, 75)
    normal, _, _ = describe_group(study, [row], 75, "stats_transfer")
    notional_windows = (1_039_000, 1_239_000)
    rocket = load_scores(study, replace(cfg, batch=64), 75)
    primary_batch = pd.read_csv(study.output / "batch_comparison.csv").iloc[0]
    rocket_seconds = (
        rocket.seconds if cfg.batch == 64 else float(primary_batch.seconds_128)
    )
    cost = []
    for experiment, seconds in [("E3", row.seconds), ("E6", rocket_seconds)]:
        cost.append(
            {
                "experiment": experiment,
                "dev75_score_seconds": seconds,
                "windows_per_second": 4500 / seconds,
                "test_hours_eligible": seconds * notional_windows[0] / (4500 * 3600),
                "test_hours_full_grid": seconds * notional_windows[1] / (4500 * 3600),
            }
        )
    write_table(study.output, "stats_transfer", normal)
    write_table(study.output, "test_cost_forecast", cost)


def freeze_configuration(study: ContextStudy, cfg: ContextConfig, chosen: dict) -> dict:
    """Зафиксировать воспроизводимый вариант до открытия 57 Calibration-прогонов."""
    frozen = study.output / "frozen_configuration.json"
    selector, choice = study.selection(cfg)
    audit = read_json(study.data_path / "data.json")
    if frozen.exists():
        payload = read_json(frozen)
        if (
            payload["configuration"] != asdict(cfg)
            or payload["context_window_ids"] != choice["window_ids"]
            or payload["checkpoint_sha256"] != CHECKPOINT_SHA256
            or any(
                _sha256(study.output / name) != checksum
                for name, checksum in payload["artifacts"].items()
            )
        ):
            raise ValueError(
                "Зафиксированная конфигурация или её артефакты изменились."
            )
        return payload
    source = load_tep_file(study.root / "data/raw/TEP_FaultFree_Training.RData")
    channel_scaler = ChannelScaler().fit(
        source.loc[source.simulationRun.isin(audit["roles"]["train"])], ALL_CHANNELS
    )
    artifacts = {}
    for kind in ("rocket", "stats"):
        model, matrices, _ = study.space(kind)
        name = f"frozen_{kind}.joblib"
        path = study.output / name
        temporary = path.with_suffix(".part")
        joblib.dump(
            {
                "channel_scaler": channel_scaler,
                "feature_transform": model,
                "active_components": 8,
                "normal_context": matrices["train"][selector],
                "context_window_ids": choice["window_ids"],
            },
            temporary,
            compress=3,
        )
        temporary.replace(path)
        artifacts[name] = _sha256(path)
    payload = {
        "status": "stable" if chosen["all_pairs_pass"] else "experimental_fallback",
        "configuration": asdict(cfg),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "train_fit_windows": 18000,
        "train_run_ids": audit["roles"]["train"],
        "context_window_ids": choice["window_ids"],
        "context_indices": selector.tolist(),
        "context_run_count": choice["n_runs"],
        "representations": ["rocket", "stats"],
        "target_fpr": ALPHA,
        "decision": "score > threshold",
        "criteria": CRITERIA,
        "calibration_run_ids": audit["reserved_calibration"],
        "dev75_selection": chosen,
        "violated_criteria": [
            name
            for name, violates in {
                "spearman_min": chosen["min_spearman"] < CRITERIA["spearman_min"],
                "window_flip_max": chosen["max_window_flip"]
                > CRITERIA["window_flip_max"],
                "run_flip_max": chosen["max_run_flip"] > CRITERIA["run_flip_max"],
            }.items()
            if violates
        ],
        "batching": {
            "order": "simulation_run, sample_end ascending",
            "dev_edges": [0, 1200, 3000, 4500],
            "official_applicable": "chronological nonshuffled packets; fixed segment boundaries if resuming",
            "final_calibration_edges": [0, 3420],
        },
        "artifacts": artifacts,
    }
    write_json(frozen, payload)
    return payload


def final_calibration(study: ContextStudy, cfg: ContextConfig, frozen: dict) -> None:
    """Калибровать оба семейства на нормальных прогонах после фиксации."""
    frozen_path = study.output / "frozen_configuration.json"
    if read_json(frozen_path) != frozen:
        raise ValueError("Сначала сохраните итоговую конфигурацию.")
    final_path = study.data_path / "final.npy"
    if not (study.data_path / "final_data.json").exists():
        prepare_data(study.root, study.data_path, final=True)
    raw = np.load(final_path, mmap_mode="r", allow_pickle=False)
    meta = pd.read_csv(study.data_path / "final.csv")
    if (
        list(meta.simulation_run.unique()) != frozen["calibration_run_ids"]
        or len(meta) != 3420
        or not meta.label.eq(0).all()
    ):
        raise ValueError("Неверные данные окончательной калибровки.")
    thresholds, rows = [], []
    for kind in ("rocket", "stats"):
        task = replace(cfg, kind=kind)
        context, _, _ = study.matrices(task)
        model, _, _ = study.space(kind)
        with threadpool_limits(limits=study.threads):
            z = np.ascontiguousarray(model.transform(raw)[:, :8])
        directory = study.output / f"calibration_{kind}"
        directory.mkdir(exist_ok=True)
        signature = {
            "frozen_sha256": _sha256(frozen_path),
            "matrix_sha256": array_sha(z),
            "context_sha256": array_sha(context),
        }
        signature_path = directory / "signature.json"
        if signature_path.exists() and read_json(signature_path) != signature:
            raise ValueError("Кэш окончательной калибровки имеет другие входы.")
        write_json(signature_path, signature)
        detector = None
        for i, start in enumerate(range(0, len(z), cfg.batch)):
            packet = directory / f"final_{i:04d}.json"
            indices = list(range(start, min(start + cfg.batch, len(z))))
            if packet.exists():
                if read_json(packet)["positions"] != indices:
                    raise ValueError("Сохранённые границы Calibration изменились.")
                continue
            if perf_counter() > study.deadline:
                raise BudgetExceeded(
                    f"Окончательная калибровка {kind}: готово {start} из {len(z)} окон."
                )
            if detector is None:
                detector = ValidationContext(study.checkpoint, task, study.device).fit(
                    context
                )
            scores, timing = measure(
                partial(detector.score, z[indices]), device=study.device
            )
            write_json(
                packet, {"positions": indices, "scores": scores.tolist(), **timing}
            )
        summary = load_packets(directory, "final", len(z))
        if summary is None:
            raise RuntimeError("Калибровка не завершена.")
        score, timing = summary
        threshold = strict_threshold(score)
        thresholds.append(
            {
                "representation": kind,
                "batch": cfg.batch,
                "score_seconds": float(timing.seconds.sum()),
                **normal_metrics(meta.simulation_run.to_numpy(), score, threshold),
            }
        )
        rows.append(
            meta[["simulation_run", "sample_end"]].assign(
                representation=kind, score=score, alarm=score > threshold
            )
        )
    pd.concat(rows, ignore_index=True).to_csv(
        study.output / "final_calibration_scores.csv", index=False
    )
    write_table(study.output, "final_calibration_metrics", thresholds)
    write_json(
        study.output / "calibrated_thresholds.json",
        {
            "decision": "score > threshold",
            "target_fpr": ALPHA,
            "configuration_sha256": _sha256(frozen_path),
            "thresholds": thresholds,
        },
    )


def finish_study(study: ContextStudy) -> None:
    """Применить зафиксированный порядок выбора и завершить проверку."""
    candidates_path = study.output / "preliminary_selection.json"
    candidates = (
        read_json(candidates_path)["candidates"]
        if candidates_path.exists()
        else preliminary_tables(study)
    )
    chosen_path = study.output / "finalist_selection.json"
    chosen = (
        read_json(chosen_path)["selected"]
        if chosen_path.exists()
        else run_finalists(study, candidates)
    )
    base = ContextConfig(
        selection=chosen["method"], n_context=chosen["size"], context_seed=42
    )
    cfg = check_batch(study, base)
    check_stats(study, cfg)
    manifest = freeze_configuration(study, cfg, chosen)
    print(
        f"Зафиксирована конфигурация: {cfg.selection}, {cfg.n_context} окон, пакет {cfg.batch}",
        flush=True,
    )
    final_calibration(study, cfg, manifest)
