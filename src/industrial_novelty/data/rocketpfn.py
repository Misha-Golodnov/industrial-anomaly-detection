"""Нормальные окна TEP для технического пилота RocketPFN без открытия отказов."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from industrial_novelty.data.experiment import split_run_ids
from industrial_novelty.data.loading import load_tep_file
from industrial_novelty.data.scaling import ChannelScaler
from industrial_novelty.data.schema import (
    ALL_CHANNELS,
    ID_COLUMNS,
    SHUTDOWN_PRESSURE_KPA,
)
from industrial_novelty.data.windows import WindowBatch, windows_from_frame


@dataclass(frozen=True)
class NormalPilotData:
    """Непересекающиеся нормальные выборки и воспроизводимый порядок контекста."""

    parts: dict[str, WindowBatch]
    scaler: ChannelScaler
    train_order: np.ndarray
    audit: dict[str, Any]

    def nested_context_indices(self, n: int) -> np.ndarray:
        """Вернуть вложенную подвыборку окон train, не меняя порядок при росте n."""
        if not isinstance(n, (int, np.integer)) or not 1 <= n <= len(self.train_order):
            raise ValueError(
                f"Размер контекста должен быть от 1 до {len(self.train_order)}."
            )
        return self.train_order[:n].copy()


def prepare_normal_pilot(
    data_dir: Path | str,
    *,
    seed: int = 42,
    train_runs: int = 20,
    dev_runs: int = 3,
    calibration_runs: int = 5,
    test_runs: int = 5,
    window_size: int = 24,
    stride: int = 8,
) -> NormalPilotData:
    """Разделить единственный нормальный training-файл по целым прогонам.

    Полный список прогонов сначала разделяется на 60% train, около 15% dev,
    12.5% calibration и 12.5% test. Затем применяются ограничения числа прогонов.
    При 500 прогонах округление даёт 300/75/62/63. Все четыре части находятся
    внутри одного исходного файла: одинаковые simulationRun из разных файлов
    не приходится автоматически считать независимыми. Это технический пилот,
    а не официальный TEP Test и не основной научный эксперимент E1-E6.

    Средние и масштабы каналов оцениваются по сырым строкам выбранных train
    прогонов. Dev, calibration и test не участвуют ни в этой подгонке, ни в
    выборе контекстных окон. Отказы и FaultFree_Testing не читаются.
    """
    requested = {
        "train": train_runs,
        "dev": dev_runs,
        "calibration": calibration_runs,
        "test": test_runs,
    }
    if any(not isinstance(n, (int, np.integer)) or n < 1 for n in requested.values()):
        raise ValueError("Число прогонов каждой части должно быть положительным целым.")
    if window_size < 1 or stride < 1:
        raise ValueError("window_size и stride должны быть положительными.")
    path = Path(data_dir) / "TEP_FaultFree_Training.RData"
    source_sha256 = _sha256(path)
    frame = load_tep_file(path)
    quality = _validate_normal_frame(frame)
    full_roles = _split_roles(frame["simulationRun"].to_numpy(), seed=seed)
    selected: dict[str, np.ndarray] = {}
    for role, ids in full_roles.items():
        if requested[role] > len(ids):
            raise ValueError(
                f"Для {role} запрошено {requested[role]} прогонов, доступно {len(ids)}."
            )
        selected[role] = ids[: requested[role]]

    train_frame = frame.loc[frame["simulationRun"].isin(selected["train"])]
    scaler = ChannelScaler().fit(train_frame, ALL_CHANNELS)
    constants = [
        channel
        for channel in ALL_CHANNELS
        if train_frame[channel].min() == train_frame[channel].max()
    ]
    del train_frame
    parts: dict[str, WindowBatch] = {}
    for role, ids in selected.items():
        subset = frame.loc[frame["simulationRun"].isin(ids)]
        batch = windows_from_frame(
            subset,
            channels=ALL_CHANNELS,
            window_size=window_size,
            stride=stride,
            scaler=scaler,
            fault_onset_sample=None,
            shutdown_pressure=SHUTDOWN_PRESSURE_KPA,
            split=role,
        )
        if len(batch) == 0:
            raise ValueError(
                f"В части {role} нет окон. Проверьте длину прогона и окна."
            )
        if batch.meta["post_shutdown"].any():
            raise ValueError(f"Нормальная часть {role} содержит аварийный останов.")
        parts[role] = batch
    del subset, frame
    train_order = np.random.default_rng(seed).permutation(len(parts["train"]))
    audit: dict[str, Any] = {
        "source_file": str(path.resolve()),
        "source_sha256": source_sha256,
        "seed": seed,
        "window_size": window_size,
        "stride": stride,
        "channels": list(ALL_CHANNELS),
        "full_run_roles": {role: ids.tolist() for role, ids in full_roles.items()},
        "selected_run_roles": {role: ids.tolist() for role, ids in selected.items()},
        "counts": {
            role: {"n_runs": len(selected[role]), "n_windows": len(batch)}
            for role, batch in parts.items()
        },
        "quality": quality,
        "constant_training_channels": constants,
        "scaler_fit_role": "train",
        "scaler_fit_rows": sum(
            quality["run_lengths"][str(int(run))] for run in selected["train"]
        ),
        "source_scope": "Only TEP_FaultFree_Training; no official test or fault data opened",
        "context_sampling": "Seeded nested random permutation of selected train windows",
        "limitations": (
            "Pilot splits are within the official normal training file. Overlapping windows "
            "within each run remain dependent. Context windows are not independent samples."
        ),
    }
    return NormalPilotData(parts, scaler, train_order, audit)


def _split_roles(run_ids: np.ndarray, *, seed: int) -> dict[str, np.ndarray]:
    train, rest = split_run_ids(run_ids, val_fraction=0.4, seed=seed)
    remaining, dev = split_run_ids(rest, val_fraction=0.375, seed=seed + 1)
    test, calibration = split_run_ids(remaining, val_fraction=0.5, seed=seed + 2)
    return {"train": train, "dev": dev, "calibration": calibration, "test": test}


def _validate_normal_frame(frame: pd.DataFrame) -> dict[str, Any]:
    required = (*ID_COLUMNS, *ALL_CHANNELS)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Отсутствуют обязательные столбцы: {missing}.")
    if len(frame) == 0:
        raise ValueError("Файл нормальных данных пуст.")
    for column in required:
        try:
            finite = np.isfinite(frame[column].to_numpy()).all()
        except TypeError as error:
            raise ValueError(f"Столбец {column} должен быть числовым.") from error
        if not finite:
            raise ValueError(f"Столбец {column} содержит NaN или Inf.")
    if not (frame["faultNumber"] == 0).all():
        raise ValueError(
            "Пилот принимает исключительно нормальные данные faultNumber=0."
        )
    if frame.duplicated(list(ID_COLUMNS)).any():
        raise ValueError(
            "Повторяются идентификаторы (faultNumber, simulationRun, sample)."
        )
    lengths: dict[str, int] = {}
    for run, group in frame.groupby("simulationRun", sort=True):
        samples = np.sort(group["sample"].to_numpy())
        if samples[0] != 1 or not np.array_equal(
            samples, np.arange(1, len(samples) + 1)
        ):
            raise ValueError(f"Прогон {run} должен содержать непрерывные sample от 1.")
        lengths[str(int(run))] = len(samples)
    return {
        "n_rows": len(frame),
        "n_runs": len(lengths),
        "n_channels": len(ALL_CHANNELS),
        "missing_or_nonfinite": 0,
        "duplicate_identifiers": 0,
        "all_fault_numbers_zero": True,
        "run_lengths": lengths,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
