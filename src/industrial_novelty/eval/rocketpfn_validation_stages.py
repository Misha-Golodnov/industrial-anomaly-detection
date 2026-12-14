"""Последовательность проверок на нормальных данных TEP."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from industrial_novelty.eval.rocketpfn_pilot import CHECKPOINT_SHA256, measure
from industrial_novelty.eval.rocketpfn_validation import (
    ALPHA,
    BATCH_MODES,
    CONTEXT_SEEDS,
    CRITERIA,
    DETECTOR_SEEDS,
    BudgetExceeded,
    Config,
    Validation,
    ValidationContext,
    prepare_data,
    strict_threshold,
    write_json,
)
from industrial_novelty.eval.rocketpfn_validation_report import (
    load_packets,
    report,
)


def configure_validation_runtime(repo: Path, cache: Path) -> None:
    """Локальные настройки той же версии TabPFN v2 без загрузки новых весов."""
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        {
            "TABPFN_DISABLE_TELEMETRY": "1",
            "DO_NOT_TRACK": "1",
            "HF_HUB_OFFLINE": "1",
            "SKB_DATA_DIRECTORY": str(cache / "skrub"),
            "TABPFN_MODEL_CACHE_DIR": str(
                repo / "data/processed/rocketpfn_pilot/checkpoints"
            ),
            "NUMBA_CACHE_DIR": str(cache / "numba"),
        }
    )
    if os.environ.get("FAST_TEST_MODE") == "1":
        raise ValueError("Отключите FAST_TEST_MODE перед запуском валидации.")


def plan() -> dict:
    """Определения экспериментов, фиксируемые до оценки их результатов."""
    return {
        "split_seed": 42,
        "window": 24,
        "stride": 8,
        "channels": 52,
        "dev_counts": [20, 50, 75],
        "bootstrap": 2000,
        "bootstrap_seed": 2026,
        "decision": "score > threshold",
        "alpha": ALPHA,
        "criteria": CRITERIA,
        "context_sizes": [100, 200, 500],
        "context_seeds": CONTEXT_SEEDS,
        "permutations": [1, 3, 5],
        "detector_seeds": DETECTOR_SEEDS,
        "kernel_seed": 42,
        "regressor_seed": 42,
        "pca": [8, 16, 32],
        "rocket_kernels": [100, 1000],
        "batch_modes": BATCH_MODES,
        "branching": "Пакет 64 сохраняем при прохождении критериев на Dev20. Остальные параметры меняем по одному. "
        "Операционные критерии проверяем на каждой паре seed и каждой паре форматов пакета. "
        "Если они не выполнены, базовый вариант остаётся диагностическим. "
        "Порог финальной калибровки строится только при прохождении совместной проверки.",
        "retrospective_boundaries": [0, 1200, 3000, 4500],
        "default_budget_seconds": 3600,
        "supporting_choices": "PCA8, P1 и ROCKET100 оставляем, если усложнение лишь увеличивает стоимость, "
        "при условии достаточной устойчивости. Рост дисперсии PCA сам по себе не является критерием качества.",
    }


def score_one_window(
    validation: Validation, cfg: Config, prefix: str = "batch"
) -> None:
    """Отдельно оценить 20 заранее выбранных окон и записать их задержку."""
    target = validation.output / f"{prefix}_single.json"
    if target.exists():
        return
    base = load_packets(validation.jobs / f"{prefix}_B1", "dev", 1200)
    cal = load_packets(validation.jobs / f"{prefix}_B1", "tune", 300)
    if base is None or cal is None:
        return
    idx = np.arange(20) * 60 + 29
    context, matrices, _ = validation.matrices(cfg)
    detector = ValidationContext(validation.checkpoint, cfg, validation.device).fit(
        context
    )
    rows = []
    t = strict_threshold(cal[0])
    for i in idx:
        if perf_counter() > validation.deadline:
            raise BudgetExceeded(
                "Достигнут лимит перед завершением проверки отдельных окон."
            )
        score, timing = measure(
            partial(detector.score, matrices["dev"][i : i + 1]),
            device=validation.device,
        )
        rows.append(
            {
                **timing,
                "position": int(i),
                "simulation_run": int(validation.meta["dev"].simulation_run.iloc[i]),
                "sample_end": int(validation.meta["dev"].sample_end.iloc[i]),
                "score": float(score[0]),
                "batched_score": float(base[0][i]),
                "alarm_changed": bool((score[0] > t) != (base[0][i] > t)),
            }
        )
    write_json(target, rows)


def _factors() -> list[tuple[str, Config]]:
    base = Config()
    # Сначала по одной конфигурации каждого фактора, затем повторы для устойчивости.
    first = [
        ("context_200_42", replace(base, n_context=200)),
        ("context_500_42", replace(base, n_context=500)),
        ("factor_stats", replace(base, kind="stats")),
        ("pca_rocket_16", replace(base, pca=16)),
        ("pca_stats_16", replace(base, kind="stats", pca=16)),
        ("kernels_1000", replace(base, kernels=1000)),
        ("perm_3_42", replace(base, permutations=3)),
        ("perm_5_42", replace(base, permutations=5)),
    ]
    contexts = [
        (f"context_{size}_{seed}", replace(base, n_context=size, context_seed=seed))
        for size in (100, 200, 500)
        for seed in CONTEXT_SEEDS[1:]
    ]
    pca = [
        ("pca_rocket_32", replace(base, pca=32)),
        ("pca_stats_32", replace(base, kind="stats", pca=32)),
    ]
    permutations = [
        (f"perm_{p}_{seed}", replace(base, permutations=p, detector_seed=seed))
        for p in (1, 3, 5)
        for seed in DETECTOR_SEEDS[1:]
    ]
    refits = [
        (
            f"refit_{size}_{seed}",
            replace(base, n_context=size, context_seed=seed, refit_features=True),
        )
        for size in (100, 200, 500)
        for seed in CONTEXT_SEEDS
    ]
    return first + contexts + pca + permutations + refits


def selected_size(tables: dict[str, pd.DataFrame]) -> int | None:
    """Самый малый контекст, прошедший три пары seed в обоих исследованиях."""
    rows = tables["context_stability"]
    if rows.empty:
        return None
    for size in (100, 200, 500):
        group = rows.loc[
            rows.factor.isin([f"context_{size}", f"refit_{size}"]) & rows.dev.eq(20)
        ]
        if len(group) == 6 and group.passes.all():
            return size
    return None


def run_experiments(v: Validation, phase: str) -> None:
    """Независимо возобновляемые исследования с общим бюджетом текущего запуска."""
    log_path = v.output / f"{phase}_status.json"
    log = {}
    base = Config()

    def run(name: str, cfg: Config, n_dev: int = 20, mode: str = "B1") -> bool:
        try:
            v.job(name, cfg, n_dev=n_dev, mode=mode, query_only=(mode != "B1"))
        except BudgetExceeded as err:
            log[name] = {"status": "budget", "reason": str(err)}
        except (ValueError, RuntimeError, MemoryError) as err:
            log[name] = {"status": "error", "reason": f"{type(err).__name__}: {err}"}
            print(name, log[name], flush=True)
        else:
            log[name] = {"status": "ok", "dev": n_dev}
        write_json(log_path, log)
        return log[name]["status"] == "ok"

    if phase == "batch":
        for mode in BATCH_MODES:
            run(f"batch_{mode}", base, mode=mode)
        try:
            score_one_window(v, base)
        except BudgetExceeded as err:
            log["single"] = {"status": "budget", "reason": str(err)}
            write_json(log_path, log)
    elif phase in {"factors", "refit", "permutations"}:
        jobs = _factors()
        if phase != "factors":
            prefix = "refit_" if phase == "refit" else "perm_"
            jobs = [(name, cfg) for name, cfg in jobs if name.startswith(prefix)]
        for name, cfg in jobs:
            if perf_counter() > v.deadline:
                log[name] = {
                    "status": "budget",
                    "reason": "Лимит текущего запуска достигнут.",
                }
                continue
            run(name, cfg)
        write_json(log_path, log)
    elif phase == "coverage":
        run("batch_B1", base, 75)
        run("batch_B2", base, 75, "B2")
        run("factor_stats", replace(base, kind="stats"), 75)
    elif phase == "expand":
        # Этапы идут в порядке роста. Сохранённые пакеты Dev20 повторно не считаются.
        for n in (50, 75):
            for mode in ("B1", "B2", "B3", "B4"):
                run(f"batch_{mode}", base, n, mode)
    elif phase == "joint":
        before = report(v.output)
        size = selected_size(before)
        cfg = replace(base, n_context=size or 100)
        preliminary = before["batch_stability"]
        passed_batch = False
        if not preliminary.empty:
            rows = preliminary.loc[
                preliminary.factor.eq("batch") & preliminary.dev.eq(20)
            ]
            passed_batch = len(rows) == 4 and bool(rows.passes.all())
        write_json(
            v.output / "joint_candidate.json",
            {
                "config": asdict(cfg),
                "context_size_passed_dev20": size,
                "batch_passed_dev20": passed_batch,
                "status": "candidate" if size and passed_batch else "diagnostic_only",
                "reason": "Самый малый устойчивый контекст и исходная конфигурация признаков"
                if size and passed_batch
                else "Неполная проверка или превышение критериев Dev20. Замер базовой конфигурации для оценки затрат.",
            },
        )
        # Базовые блоки переиспользуем при полном совпадении конфигурации.
        prefix = "batch" if cfg == base else "joint"
        run(f"{prefix}_B1", cfg, 75)
        run("factor_stats", replace(cfg, kind="stats"), 75) if cfg == base else run(
            "joint_stats", replace(cfg, kind="stats"), 75
        )
        if not (size and passed_batch):
            check_final(v, cfg, prefix, eligible=False)
            return
        for seed in CONTEXT_SEEDS:
            name = f"joint_context_{cfg.n_context}_{seed}"
            run(name, replace(cfg, context_seed=seed), 75)
        for mode in ("B2", "B3", "B4", "B5"):
            run(f"{prefix}_{mode}", cfg, 75, mode)
        check_final(v, cfg, prefix, eligible=bool(size and passed_batch))
    else:
        raise ValueError(f"Неизвестный этап {phase}.")
    report(v.output)


def check_final(v: Validation, cfg: Config, prefix: str, *, eligible: bool) -> None:
    """Фиксировать параметры до доступа к 57 зарезервированным прогонам."""
    tables = report(v.output)
    b = tables["batch_stability"]
    c = tables["context_stability"]
    b = (
        b.loc[
            b.factor.eq("joint_batch" if prefix == "joint" else "batch") & b.dev.eq(75)
        ]
        if not b.empty
        else b
    )
    c = (
        c.loc[c.factor.eq(f"joint_context_{cfg.n_context}") & c.dev.eq(75)]
        if not c.empty
        else c
    )
    acceptable = (
        eligible and len(b) == 4 and len(c) == 3 and b.passes.all() and c.passes.all()
    )
    fixed_path = v.output / "protocol.json"
    proposal = {
        "status": "frozen" if acceptable else "not_selected",
        "diagnostic_config": asdict(cfg),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "decision": "score > threshold",
        "target_fpr": ALPHA,
        "batch_order": "simulation_run ascending, sample_end ascending, chronological batches",
        "dev_batch_breakpoints": [1200, 3000, 4500],
        "dev75_batch_pairs": len(b),
        "dev75_context_pairs": len(c),
        "preliminary_passed": bool(eligible),
        "reason": "Кандидат прошёл согласованные проверки."
        if acceptable
        else "Проверки не завершены либо критерии устойчивости превышены. Окончательный порог не рассчитан.",
    }
    if acceptable:
        proposal["selected_config"] = asdict(cfg)
        _, _, features = v.matrices(cfg)
        proposal["context_window_ids"] = features["context_window_ids"]
        proposal["feature_fit_window_ids"] = features["fit_window_ids"]
    write_json(fixed_path, proposal)
    if not acceptable:
        return
    # Сохранённый протокол уже существует. Выбор гиперпараметров на этом закончен.
    prepare_data(v.root, v.data_path, final=True)
    context, _, _ = v.matrices(cfg)
    key = (cfg.kind, cfg.pca, cfg.kernels, cfg.kernel_seed, tuple(v.contexts[42][:100]))
    extractor = v.features[key][0]
    raw = np.load(v.data_path / "final.npy", mmap_mode="r", allow_pickle=False)
    model = ValidationContext(v.checkpoint, cfg, v.device).fit(context)
    folder = v.output / "final_calibration"
    folder.mkdir(exist_ok=True)
    scores = []
    for start in range(0, len(raw), cfg.batch):
        path = folder / f"{start:05d}.json"
        if path.exists():
            scores.extend(json.loads(path.read_text(encoding="utf-8"))["scores"])
            continue
        if perf_counter() > v.deadline:
            raise BudgetExceeded(
                "Окончательная калибровка приостановлена; пакеты сохранены."
            )
        z = extractor.transform(raw[start : start + cfg.batch])
        values = model.score(z)
        scores.extend(values.tolist())
        write_json(
            path,
            {
                "start": start,
                "stop": min(start + cfg.batch, len(raw)),
                "scores": values.tolist(),
            },
        )
    threshold = strict_threshold(np.asarray(scores))
    sc = np.asarray(scores)
    pd.read_csv(v.data_path / "final.csv").assign(
        score=sc, alarm=sc > threshold
    ).to_csv(v.output / "final_scores.csv", index=False)
    write_json(
        v.output / "calibrated_threshold.json",
        {
            "threshold": threshold,
            "target_fpr": ALPHA,
            "comparator": ">",
            "windows": len(sc),
            "empirical_fpr": float((sc > threshold).mean()),
        },
    )
