"""Фиксированное представление TEP и способы отбора контекста TabPFN."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from industrial_novelty.data.rocketpfn import _sha256
from industrial_novelty.eval.rocketpfn_pilot import measure
from industrial_novelty.eval.rocketpfn_validation import (
    BudgetExceeded,
    Config,
    Validation,
    context_indices,
    window_ids,
    write_json,
)
from industrial_novelty.eval.rocketpfn_validation_stages import (
    configure_validation_runtime,
)
from industrial_novelty.models.rocketpfn_features import PilotFeatures

SIZES = (100, 200, 500)
PRELIMINARY_SEEDS = (42, 43, 44)
FINAL_SEEDS = (*PRELIMINARY_SEEDS, 45, 46)
METHODS = ("random", "balanced", "cluster")
KMEANS_N_INIT = 3


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def array_sha(values: np.ndarray) -> str:
    return hashlib.sha256(values.tobytes()).hexdigest()


def previous_cache(root: Path) -> Path:
    return root / "data/processed/rocketpfn_pilot/validation_cache/seed42"


def prepare_study_data(root: Path, output: Path) -> None:
    """Взять прежние данные после проверки источника и точного разбиения."""
    old = previous_cache(root) / "data"
    manifest = read_json(old / "data.json")
    raw = root / "data/raw/TEP_FaultFree_Training.RData"
    pilot = read_json(root / "results/rocketpfn_tep_pilot/seed42/manifest.json")["data"]
    if (
        _sha256(raw) != manifest["source_sha256"]
        or manifest["roles"] != pilot["full_run_roles"]
        or manifest["preliminary_calibration"]
        != pilot["selected_run_roles"]["calibration"]
        or manifest["counts"] != {"train": 18000, "tune": 300, "dev": 4500}
    ):
        raise ValueError("Сохранённые данные отличаются от разбиения пилота.")
    if len(set().union(*map(set, manifest["roles"].values()))) != 500:
        raise ValueError("В ролях данных должно быть 500 различных прогонов.")
    target = output / "data"
    target.mkdir(parents=True, exist_ok=True)
    for role, count in manifest["counts"].items():
        for suffix in ("csv", "npy"):
            name = f"{role}.{suffix}"
            path = target / name
            if not path.exists():
                temporary = path.with_suffix(".part")
                shutil.copyfile(old / name, temporary)
                temporary.replace(path)
            elif _sha256(path) != _sha256(old / name):
                raise ValueError(f"Копия {name} отличается от сохранённых данных.")
        meta = pd.read_csv(target / f"{role}.csv")
        X = np.load(target / f"{role}.npy", mmap_mode="r", allow_pickle=False)
        role_runs = (
            manifest["preliminary_calibration"]
            if role == "tune"
            else manifest["roles"][role]
        )
        if (
            X.shape != (count, 24, 52)
            or list(meta.simulation_run.unique()) != role_runs
            or not meta.groupby("simulation_run").size().eq(60).all()
            or not meta.label.eq(0).all()
            or meta.duplicated(["simulation_run", "sample_end"]).any()
        ):
            raise ValueError(f"Неверная сетка окон {role}.")
    write_json(target / "data.json", manifest)


@dataclass(frozen=True)
class ContextConfig(Config):
    selection: Literal["random", "balanced", "cluster"] = "balanced"


def study_job_name(cfg: ContextConfig) -> str:
    base = f"{cfg.kind}_{cfg.selection}_{cfg.n_context}_{cfg.context_seed}"
    return base if cfg.batch == 64 else f"{base}_batch{cfg.batch}"


def select_context(
    train: np.ndarray, runs: np.ndarray, cfg: ContextConfig
) -> tuple[np.ndarray, dict]:
    """Вернуть реальные уникальные окна. Для одинакового seed порядок общий."""
    order = context_indices(runs, cfg.context_seed)
    n = cfg.n_context
    details = {}
    if cfg.selection == "balanced":
        return order[:n], details
    if cfg.selection == "random":
        chosen = np.random.default_rng(cfg.context_seed).choice(len(train), n, False)
    else:
        clusters = KMeans(
            n_clusters=n, random_state=cfg.context_seed, n_init=KMEANS_N_INIT
        ).fit(train)
        distance = np.sum(
            (train - clusters.cluster_centers_[clusters.labels_]) ** 2, axis=1
        )
        sorted_idx = np.lexsort((np.arange(len(train)), distance, clusters.labels_))
        _, starts = np.unique(clusters.labels_[sorted_idx], return_index=True)
        chosen = sorted_idx[starts]
        details = {
            "inertia": float(clusters.inertia_),
            "iterations": int(clusters.n_iter_),
        }
    if len(chosen) != n:
        raise ValueError(f"Отбор {cfg.selection} вернул {len(chosen)} окон вместо {n}.")
    return order[np.isin(order, chosen)], details


class ContextStudy(Validation):
    """Использовать существующий скоринг по пакетам с полным обучением PCA."""

    def __init__(self, root: Path, output: Path, *, budget_seconds: float) -> None:
        configure_validation_runtime(root, output / "runtime")
        prepare_study_data(root, output)
        super().__init__(root, output, budget_seconds=budget_seconds)
        self.fingerprint["context_study_code"] = _sha256(Path(__file__))
        self.spaces: dict[str, tuple[PilotFeatures, dict[str, np.ndarray], dict]] = {}
        self.selection_dir = output / "contexts"
        self.selection_dir.mkdir(exist_ok=True)

    def space(
        self, kind: Literal["rocket", "stats"]
    ) -> tuple[PilotFeatures, dict[str, np.ndarray], dict]:
        """Первые восемь направлений полного SVD используются в детекторе."""
        if kind in self.spaces:
            return self.spaces[kind]
        estimator = PilotFeatures(
            kind,
            n_components=32 if kind == "rocket" else 8,
            n_kernels=100,
            seed=42,
            n_jobs=self.threads,
        )
        with threadpool_limits(limits=self.threads):
            train, fitting = measure(
                partial(estimator.fit_transform, self.arrays["train"])
            )
            matrices = {"train": np.ascontiguousarray(train[:, :8])}
            timing = {}
            for role in ("tune", "dev"):
                projection, timing[role] = measure(
                    partial(estimator.transform, self.arrays[role])
                )
                matrices[role] = np.ascontiguousarray(projection[:, :8])
        details = {
            **estimator.metadata(),
            "active_components": 8,
            "fit_total": fitting,
            "transform": timing,
            "matrices_sha256": {
                name: array_sha(data) for name, data in matrices.items()
            },
        }
        write_json(self.output / f"space_{kind}.json", details)
        np.save(
            self.output / f"train_pca_{kind}.npy", matrices["train"], allow_pickle=False
        )
        self.spaces[kind] = estimator, matrices, details
        return self.spaces[kind]

    def selection(self, cfg: ContextConfig) -> tuple[np.ndarray, dict]:
        """Для честного E1-E6 оба семейства используют одинаковые ID окон."""
        _, matrices, info = self.space("rocket")
        train = matrices["train"]
        base = f"{cfg.selection}_{cfg.n_context}_{cfg.context_seed}"
        path = self.selection_dir / f"{base}.json"
        signature = {
            "fingerprint": self.fingerprint["context_study_code"],
            "train_sha256": info["matrices_sha256"]["train"],
            "method": cfg.selection,
            "seed": cfg.context_seed,
            "size": cfg.n_context,
        }
        if path.exists():
            saved = read_json(path)
            if saved["signature"] != signature:
                raise ValueError(f"Изменилась конфигурация отбора {base}.")
            return np.asarray(saved["indices"], dtype=int), saved
        if perf_counter() > self.deadline:
            raise BudgetExceeded(f"Истёк бюджет перед отбором {base}.")
        meta = self.meta["train"]
        with threadpool_limits(limits=self.threads):
            (idx, cluster), timing = measure(
                partial(select_context, train, meta.simulation_run.to_numpy(), cfg)
            )
            distances = (
                NearestNeighbors(n_neighbors=1)
                .fit(train[idx])
                .kneighbors(train)[0]
                .ravel()
            )
            ks = [
                float(ks_2samp(train[:, j], train[idx, j]).statistic) for j in range(8)
            ]
        if np.unique(idx).size != cfg.n_context:
            raise ValueError("Контекст должен содержать уникальные окна.")
        chosen = meta.iloc[idx]
        np.save(
            self.selection_dir / f"{base}_distances.npy", distances, allow_pickle=False
        )
        details = {
            "signature": signature,
            "indices": idx.tolist(),
            "window_ids": window_ids(chosen),
            "window_counts_per_run": {
                str(k): int(v) for k, v in chosen.simulation_run.value_counts().items()
            },
            "window_counts_per_sample_end": {
                str(k): int(v) for k, v in chosen.sample_end.value_counts().items()
            },
            "n_runs": int(chosen.simulation_run.nunique()),
            "distance_mean": float(distances.mean()),
            "distance_median": float(np.median(distances)),
            "distance_p95": float(np.quantile(distances, 0.95)),
            "ks_per_component": ks,
            "selection_timing": timing,
            "cluster": cluster,
        }
        write_json(path, details)
        return idx, details

    def matrices(
        self, cfg: ContextConfig
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
        idx, selection = self.selection(cfg)
        _, matrices, details = self.space(cfg.kind)
        return (
            matrices["train"][idx],
            {name: matrices[name] for name in ("tune", "dev")},
            {
                **details,
                "context_window_ids": selection["window_ids"],
                "context_runs": selection["n_runs"],
            },
        )
