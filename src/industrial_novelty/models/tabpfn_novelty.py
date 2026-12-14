"""Локальная оценка плотности TabPFN на нормальном числовом контексте."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np


def _finite_matrix(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError("Ожидалась двумерная матрица с непустым набором признаков.")
    if not np.isfinite(matrix).all():
        raise ValueError("Матрица содержит NaN или Inf.")
    return np.ascontiguousarray(matrix)


@contextmanager
def _scoped_seed(seed: int, device: str) -> Iterator[None]:
    """Восстановить RNG вызывающего кода после оценки одного пакета."""
    import torch

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    devices = (
        list(range(torch.cuda.device_count()))
        if device.startswith("cuda") and torch.cuda.is_available()
        else []
    )
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed_all(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class TabPFNNormalContext:
    """Хранить нормальный контекст и возвращать ``-outliers`` оригинального API.

    Весовая модель v2 читается только из явно указанного локального checkpoint.
    Для вещественных PCA-признаков применяется только локальный регрессор.
    Фиксация seed обеспечивает повторяемость одинакового вызова, но не обещает
    инвариантность к порядку строк или разбиению на пакеты: расширение добавляет
    случайный фиктивный признак при вычислении маргинальной плотности.
    """

    def __init__(
        self,
        checkpoint: Path,
        device: str = "cpu",
        seed: int = 42,
        n_permutations: int = 1,
    ) -> None:
        if n_permutations < 1:
            raise ValueError("n_permutations должен быть положительным.")
        self.checkpoint = Path(checkpoint)
        self.device = device
        self.seed = seed
        self.n_permutations = n_permutations

    def _make_model(self) -> Any:
        import torch
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Нет локальных весов TabPFN: {self.checkpoint}")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "Запрошена CUDA, но текущая сборка PyTorch её не поддерживает."
            )
        regressor = TabPFNRegressor.create_default_for_version(
            ModelVersion.V2,
            model_path=self.checkpoint,
            device=self.device,
            random_state=self.seed,
            n_estimators=1,
            n_preprocessing_jobs=1,
            inference_precision=torch.float32,
        )
        return TabPFNUnsupervisedModel(tabpfn_clf=None, tabpfn_reg=regressor)

    def fit(self, X: np.ndarray) -> TabPFNNormalContext:
        """Передать только нормальные строки в ``fit(X)`` без внешних меток."""
        matrix = _finite_matrix(X)
        if len(matrix) < 2:
            raise ValueError("Для контекста нужны хотя бы две нормальные строки.")
        if self.n_permutations > math.factorial(matrix.shape[1]):
            raise ValueError(
                "Число перестановок превышает число уникальных порядков признаков."
            )
        started = perf_counter()
        with _scoped_seed(self.seed, self.device):
            model = self._make_model()
            model.fit(matrix)
            # fit() расширения автоматически определяет категориальные признаки.
            # Здесь все столбцы непрерывные, поэтому явно отключаем эту эвристику.
            model.set_categorical_features([])
        self.model_ = model
        self.n_features_in_ = matrix.shape[1]
        self.n_context_ = len(matrix)
        self.fit_seconds_ = perf_counter() - started
        return self

    def score(self, X: np.ndarray, batch_size: int | None = None) -> np.ndarray:
        """Чем больше значение, тем меньше оценённая плотность нормального режима.

        Каждый пакет использует один seed. Калибровка и тест должны применять
        одинаковое правило пакетирования; его стабильность проверяется отдельно.
        """
        if not hasattr(self, "model_"):
            raise RuntimeError("Сначала выполните fit на нормальном контексте.")
        matrix = _finite_matrix(X)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(
                "Количество признаков отличается от нормального контекста."
            )
        if batch_size is not None and batch_size < 1:
            raise ValueError("batch_size должен быть положительным или None.")
        if not len(matrix):
            return np.empty(0, dtype=np.float64)
        step = len(matrix) if batch_size is None else batch_size
        scores = []
        for start in range(0, len(matrix), step):
            with _scoped_seed(self.seed, self.device):
                raw = self.model_.outliers(
                    matrix[start : start + step],
                    n_permutations=self.n_permutations,
                )
            self.last_raw_format_ = {
                "type": f"{type(raw).__module__}.{type(raw).__name__}",
                "dtype": str(raw.dtype),
                "shape": list(raw.shape),
                "device": str(raw.device),
            }
            values = -raw.detach().cpu().numpy().astype(np.float64, copy=False)
            expected = min(step, len(matrix) - start)
            if values.shape != (expected,) or not np.isfinite(values).all():
                raise ValueError(
                    "TabPFN вернул некорректный формат или нечисловые оценки."
                )
            scores.append(values)
        return np.concatenate(scores)
