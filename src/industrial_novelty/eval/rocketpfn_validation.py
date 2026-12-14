"""Нормальная валидация TabPFN v2 с возобновляемым расчётом score."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import numpy as np
import pandas as pd

from industrial_novelty.data.loading import load_tep_file
from industrial_novelty.data.rocketpfn import (
    _sha256,
    _split_roles,
    _validate_normal_frame,
)
from industrial_novelty.data.scaling import ChannelScaler
from industrial_novelty.data.schema import ALL_CHANNELS, SHUTDOWN_PRESSURE_KPA
from industrial_novelty.data.windows import WindowBatch, windows_from_frame
from industrial_novelty.eval.rocketpfn_pilot import (
    CHECKPOINT_SHA256,
    environment_report,
    measure,
)
from industrial_novelty.models.rocketpfn_features import PilotFeatures
from industrial_novelty.models.tabpfn_novelty import TabPFNNormalContext

ALPHA = 0.01
STAGES = (20, 50, 75)
CONTEXT_SEEDS = (42, 43, 44)
DETECTOR_SEEDS = (42, 43, 44)
CRITERIA = {"spearman_min": 0.99, "window_flip_max": 0.002, "run_flip_max": 0.05}
BATCH_MODES = {
    "B1": (64, False),
    "B2": (64, True),
    "B3": (32, False),
    "B4": (128, False),
    "B5": (64, False),
}


def write_json(path: Path, data: Any) -> None:
    """Сохранить JSON целиком, в том числе при прерывании между этапами."""
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def strict_threshold(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """Порог для score > threshold с не более floor(alpha*n) тревогами."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Для порога нужен непустой конечный вектор оценок.")
    if not 0 <= alpha < 1:
        raise ValueError("alpha должна принадлежать [0, 1).")
    index = len(values) - 1 - int(np.floor(alpha * len(values)))
    return float(np.partition(values, index)[index])


def context_indices(runs: np.ndarray, seed: int) -> np.ndarray:
    """Перемешать прогоны и брать по одному окну из каждого за проход."""
    rng = np.random.default_rng(seed)
    group_ids = rng.permutation(np.unique(runs))
    lists = [rng.permutation(np.flatnonzero(runs == run)) for run in group_ids]
    return np.array(
        [
            group[i]
            for i in range(max(map(len, lists)))
            for group in lists
            if i < len(group)
        ]
    )


def prepare_data(repo: Path, out: Path, *, final: bool = False) -> dict:
    """Использовать проверенное разбиение пилота и только нужные роли."""
    path = repo / "data/raw/TEP_FaultFree_Training.RData"
    pilot = json.loads(
        (repo / "results/rocketpfn_tep_pilot/seed42/manifest.json").read_text(
            encoding="utf-8"
        )
    )["data"]
    digest = _sha256(path)
    if digest != pilot["source_sha256"]:
        raise ValueError("Контрольная сумма TEP отличается от пилота.")
    frame = load_tep_file(path)
    quality = _validate_normal_frame(frame)
    roles = {
        k: list(map(int, v))
        for k, v in _split_roles(frame.simulationRun.to_numpy(), seed=42).items()
    }
    if roles != pilot["full_run_roles"] or sum(map(len, roles.values())) != len(
        set().union(*map(set, roles.values()))
    ):
        raise ValueError("Разбиение отличается от пилота или прогоны пересекаются.")
    tune = pilot["selected_run_roles"]["calibration"]
    reserved = sorted(set(roles["calibration"]) - set(tune))
    scaler = ChannelScaler().fit(
        frame.loc[frame.simulationRun.isin(roles["train"])], ALL_CHANNELS
    )

    def windows(run_ids: list[int], role: str) -> WindowBatch:
        batch = windows_from_frame(
            frame.loc[frame.simulationRun.isin(run_ids)],
            channels=ALL_CHANNELS,
            scaler=scaler,
            window_size=24,
            stride=8,
            fault_onset_sample=None,
            shutdown_pressure=SHUTDOWN_PRESSURE_KPA,
            split=role,
        )
        if (batch.meta.label != 0).any() or batch.meta.post_shutdown.any():
            raise ValueError(
                f"В части {role} неожиданно присутствует отказ или останов."
            )
        if (
            batch.X.shape != (60 * len(run_ids), 24, 52)
            or list(batch.meta.simulation_run.unique()) != run_ids
        ):
            raise ValueError(f"Неверная сетка окон в части {role}.")
        return batch

    names = (
        {"final": reserved}
        if final
        else {"train": roles["train"], "tune": tune, "dev": roles["dev"]}
    )
    for role, run_ids in names.items():
        batch = windows(run_ids, role)
        np.save(out / f"{role}.npy", batch.X, allow_pickle=False)
        batch.meta.to_csv(out / f"{role}.csv", index=False)
        del batch
    audit = {
        "source_sha256": digest,
        "source_file": path.name,
        "roles": roles,
        "preliminary_calibration": tune,
        "reserved_calibration": reserved,
        "dev_stages": {str(n): roles["dev"][:n] for n in STAGES},
        "counts": {k: len(v) * 60 for k, v in names.items()},
        "channels": list(ALL_CHANNELS),
        "quality": {k: v for k, v in quality.items() if k != "run_lengths"},
        "window": 24,
        "stride": 8,
        "scaler_fit_runs": len(roles["train"]),
    }
    write_json(out / ("final_data.json" if final else "data.json"), audit)
    return audit


@dataclass(frozen=True)
class Config:
    kind: Literal["rocket", "stats"] = "rocket"
    n_context: int = 100
    pca: int = 8
    permutations: int = 1
    kernels: int = 100
    context_seed: int = 42
    detector_seed: int = 42
    kernel_seed: int = 42
    regressor_seed: int = 42
    refit_features: bool = False
    batch: int = 64


class ValidationContext(TabPFNNormalContext):
    """Разделить случайность регрессора и перестановок без подмены outliers."""

    def __init__(self, path: Path, config: Config, device: str) -> None:
        super().__init__(
            path,
            device=device,
            seed=config.detector_seed,
            n_permutations=config.permutations,
        )
        self.regressor_seed = config.regressor_seed

    def _make_model(self) -> Any:
        model = super()._make_model()
        model.tabpfn_reg.set_params(random_state=self.regressor_seed)
        return model


class BudgetExceeded(RuntimeError):
    """Достигнут заданный бюджет, частичные оценки сохранены."""


class Validation:
    """Один локальный набор данных, общий порядок окон и результаты по пакетам."""

    def __init__(
        self, root: Path, output: Path, *, budget_seconds: float, threads: int = 2
    ) -> None:
        import torch

        self.root, self.output = root, output
        self.deadline = perf_counter() + budget_seconds
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(threads)
        self.threads = threads
        self.checkpoint = (
            root / "data/processed/rocketpfn_pilot/checkpoints/tabpfn-v2-regressor.ckpt"
        )
        if _sha256(self.checkpoint) != CHECKPOINT_SHA256:
            raise ValueError("Контрольная сумма локальных весов не совпала.")
        self.env = environment_report()
        self.env["device"] = self.device
        self.env["threads"] = threads
        self.data_path = output / "data"
        self.meta = {
            role: pd.read_csv(self.data_path / f"{role}.csv")
            for role in ("train", "tune", "dev")
        }
        self.arrays = {
            role: np.load(
                self.data_path / f"{role}.npy", mmap_mode="r", allow_pickle=False
            )
            for role in self.meta
        }
        self.contexts = {
            seed: context_indices(self.meta["train"].simulation_run.to_numpy(), seed)
            for seed in CONTEXT_SEEDS
        }
        self.features: dict[
            tuple, tuple[PilotFeatures, dict[str, np.ndarray], dict]
        ] = {}
        self.jobs = output / "jobs"
        self.jobs.mkdir(exist_ok=True)
        from tabpfn_extensions.unsupervised import unsupervised

        audit = json.loads((self.data_path / "data.json").read_text(encoding="utf-8"))
        self.fingerprint = {
            "source": audit["source_sha256"],
            "roles": audit["roles"],
            "tune": audit["preliminary_calibration"],
            "window": audit["window"],
            "stride": audit["stride"],
            "checkpoint": CHECKPOINT_SHA256,
            "versions": self.env["versions"],
            "device": self.device,
            "threads": threads,
            "source_code": {
                p.name: _sha256(p)
                for p in [
                    Path(__file__),
                    Path(unsupervised.__file__),
                    root / "src/industrial_novelty/models/tabpfn_novelty.py",
                    root / "src/industrial_novelty/models/rocketpfn_features.py",
                    root / "src/industrial_novelty/data/windows.py",
                ]
            },
        }
        write_json(output / "environment.json", self.env)

    def matrices(self, cfg: Config) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
        """Подогнать исходное представление на фиксированных 100 Train-окнах."""
        from threadpoolctl import threadpool_limits

        idx = self.contexts[cfg.context_seed][: cfg.n_context]
        fit_idx = idx if cfg.refit_features else self.contexts[42][:100]
        key = (cfg.kind, cfg.pca, cfg.kernels, cfg.kernel_seed, tuple(fit_idx))
        if key not in self.features:
            estimator = PilotFeatures(
                cfg.kind,
                n_components=cfg.pca,
                n_kernels=cfg.kernels,
                seed=cfg.kernel_seed,
                n_jobs=self.threads,
            )
            with threadpool_limits(limits=self.threads):
                _, prep = measure(
                    partial(estimator.fit_transform, self.arrays["train"][fit_idx])
                )
                # Части одинаковы для всех контекстов. Сырой выход ROCKET держим небольшими блоками.
                matrices = {}
                transform = {}
                for role in ("tune", "dev"):
                    X = self.arrays[role]

                    def transform_role(
                        X: np.ndarray = X, estimator: PilotFeatures = estimator
                    ) -> np.ndarray:
                        return np.concatenate(
                            [
                                estimator.transform(X[j : j + 256])
                                for j in range(0, len(X), 256)
                            ]
                        )

                    matrices[role], transform[role] = measure(transform_role)
            feature_info = {
                **estimator.metadata(),
                "fit_total": prep,
                "transform": transform,
                "fit_window_ids": window_ids(self.meta["train"].iloc[fit_idx]),
            }
            self.features[key] = (estimator, matrices, feature_info)
        estimator, matrices, feature_info = self.features[key]
        context = estimator.transform(self.arrays["train"][idx])
        return (
            context,
            matrices,
            {
                **feature_info,
                "context_window_ids": window_ids(self.meta["train"].iloc[idx]),
                "context_runs": int(
                    self.meta["train"].iloc[idx].simulation_run.nunique()
                ),
            },
        )

    def job(
        self,
        name: str,
        cfg: Config,
        *,
        n_dev: int,
        mode: str = "B1",
        query_only: bool = False,
    ) -> dict:
        """Возобновить только идентичные пакеты того же эксперимента."""
        folder = self.jobs / name
        folder.mkdir(exist_ok=True)
        if n_dev not in STAGES:
            raise ValueError("Dev должен содержать 20, 50 или 75 полных прогонов.")
        context, matrices, info = self.matrices(cfg)
        tag = {
            **self.fingerprint,
            "config": asdict(cfg),
            "mode": mode,
            "query_only": query_only,
            "context_sha256": hashlib.sha256(context.tobytes()).hexdigest(),
            "matrix_sha256": {
                k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in matrices.items()
            },
            "slices": [0, 1200, 3000, 4500],
        }
        tag = json.loads(json.dumps(tag, ensure_ascii=False))
        tag_path = folder / "signature.json"
        if (
            tag_path.exists()
            and json.loads(tag_path.read_text(encoding="utf-8")) != tag
        ):
            raise ValueError(
                f"Кэш {name} относится к другой конфигурации, потребуется новый каталог результатов."
            )
        if not tag_path.exists():
            write_json(tag_path, tag)
        write_json(folder / "features.json", info)
        ids = np.arange(n_dev * 60)
        order, sizes = batch_order(ids, mode, cfg.batch)
        model: ValidationContext | None = None
        scores: dict[str, np.ndarray] = {}
        cached_timings = []
        for role, role_order, role_sizes in [
            (
                "tune",
                np.arange(len(matrices["tune"])),
                [cfg.batch] * ((len(matrices["tune"]) + cfg.batch - 1) // cfg.batch),
            ),
            ("dev", order, sizes),
        ]:
            if role == "tune" and query_only:
                continue
            data = matrices[role]
            values = np.empty(len(role_order), dtype=np.float64)
            start = 0
            for block, size in enumerate(role_sizes):
                stop = min(start + size, len(role_order))
                pos = role_order[start:stop]
                target = folder / f"{role}_{block:04d}.json"
                if target.exists():
                    row = json.loads(target.read_text(encoding="utf-8"))
                    if row["positions"] != pos.tolist():
                        raise ValueError("Границы или порядок пакета изменились.")
                else:
                    if perf_counter() > self.deadline:
                        raise BudgetExceeded(
                            f"{name} / {role}, готово {start} из {len(role_order)} окон"
                        )
                    if model is None:
                        model = ValidationContext(self.checkpoint, cfg, self.device)
                        _, fit = measure(
                            partial(model.fit, context), device=self.device
                        )
                        if not (folder / "context_fit.json").exists():
                            write_json(folder / "context_fit.json", fit)
                    result, timing = measure(
                        partial(model.score, data[pos]), device=self.device
                    )
                    row = {
                        "role": role,
                        "packet": block,
                        "positions": pos.tolist(),
                        "scores": result.tolist(),
                        **timing,
                    }
                    write_json(target, row)
                values[pos] = row["scores"]
                cached_timings.append(
                    {k: v for k, v in row.items() if k not in {"positions", "scores"}}
                    | {"n_windows": len(pos)}
                )
                start = stop
            scores[role] = values
        print(f"{name}: Dev{n_dev}, {len(cached_timings)} пакетов", flush=True)
        return {
            "scores": scores,
            "timings": pd.DataFrame(cached_timings),
            "features": info,
            "config": asdict(cfg),
            "name": name,
        }


def batch_order(
    indices: np.ndarray, mode: str, batch: int
) -> tuple[np.ndarray, list[int]]:
    """Не сдвигать хвосты Dev20/50 при увеличении числа прогонов."""
    size, shuffle = BATCH_MODES[mode]
    size = batch if mode in {"B1", "B5"} else size
    parts = np.split(indices, [x for x in (1200, 3000) if x < len(indices)])
    if shuffle:
        parts = [
            np.random.default_rng(2026 + i).permutation(part)
            for i, part in enumerate(parts)
        ]
    lengths = [
        min(size, len(part) - start)
        for part in parts
        for start in range(0, len(part), size)
    ]
    return np.concatenate(parts), lengths


def window_ids(meta: pd.DataFrame) -> list[list[int]]:
    return meta[["simulation_run", "sample_end"]].astype(int).to_numpy().tolist()
