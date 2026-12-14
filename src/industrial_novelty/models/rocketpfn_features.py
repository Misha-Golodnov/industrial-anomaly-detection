"""Представления нормальных окон для технического пилота TabPFN."""

from __future__ import annotations

from time import perf_counter
from typing import Literal

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from industrial_novelty.models.base import check_windows


def statistical_features(X: np.ndarray) -> np.ndarray:
    """Шесть статистик каждого канала; тренд измеряется на один отсчёт.

    Блоки столбцов идут в порядке mean, std, min, max, last-first, slope.
    Стандартное отклонение использует ddof=0. Параметры не подгоняются.
    """
    windows = check_windows(X, allow_empty=True).astype(np.float64, copy=False)
    if windows.shape[1] < 2 or windows.shape[2] < 1:
        raise ValueError("Нужны хотя бы два отсчёта и один канал.")
    if not np.isfinite(windows).all():
        raise ValueError("Статистики требуют конечных значений.")
    time = np.arange(windows.shape[1], dtype=np.float64)
    centered_time = time - time.mean()
    slope = np.einsum("ntc,t->nc", windows, centered_time) / np.dot(
        centered_time, centered_time
    )
    return np.concatenate(
        [
            windows.mean(axis=1),
            windows.std(axis=1, ddof=0),
            windows.min(axis=1),
            windows.max(axis=1),
            windows[:, -1] - windows[:, 0],
            slope,
        ],
        axis=1,
    )


class PilotFeatures:
    """Статистики или ROCKET, затем train-only масштабирование и PCA.

    Исходные каналы уже масштабированы общим ChannelScaler проекта.
    Оконная нормализация выключена, whitening PCA не используется.
    """

    def __init__(
        self,
        kind: Literal["stats", "rocket"] = "stats",
        *,
        n_components: int = 8,
        n_kernels: int = 100,
        seed: int = 42,
        n_jobs: int = 2,
        batch_size: int = 256,
    ) -> None:
        if kind not in {"stats", "rocket"}:
            raise ValueError("kind должен быть stats или rocket.")
        if min(n_components, n_kernels, n_jobs, batch_size) < 1:
            raise ValueError(
                "Числа компонент, ядер, потоков и размер пакета положительны."
            )
        self.kind = kind
        self.n_components = n_components
        self.n_kernels = n_kernels
        self.seed = seed
        self.n_jobs = n_jobs
        self.batch_size = batch_size

    @staticmethod
    def _panel_array(X: np.ndarray) -> np.ndarray:
        """Поменять оси time/channel, сохранив порядок отсчётов."""
        return np.ascontiguousarray(X.transpose(0, 2, 1), dtype=np.float32)

    def _validate(self, X: np.ndarray, *, training: bool) -> np.ndarray:
        windows = check_windows(X, allow_empty=not training)
        if windows.shape[1] < 2 or windows.shape[2] < 1:
            raise ValueError("Нужны хотя бы два отсчёта и один канал.")
        if not np.isfinite(windows).all():
            raise ValueError("Окна содержат NaN или Inf.")
        if not training and windows.shape[1:] != self.shape_:
            raise ValueError("Форма окна отличается от обучающей.")
        return windows

    def _raw_transform(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "stats":
            return statistical_features(X)
        if not len(X):
            return np.empty((0, 2 * self.n_kernels), dtype=np.float64)
        chunks = [
            np.asarray(
                self.rocket_.transform(
                    self._panel_array(X[start : start + self.batch_size])
                ),
                dtype=np.float64,
            )
            for start in range(0, len(X), self.batch_size)
        ]
        features = np.concatenate(chunks, axis=0)
        if features.shape != (len(X), 2 * self.n_kernels):
            raise RuntimeError("ROCKET не вернул MAX и PPV для каждого ядра.")
        if not np.isfinite(features).all():
            raise ValueError("ROCKET вернул NaN или Inf.")
        return features

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Подогнать все преобразования только по переданному Train-normal."""
        windows = self._validate(X, training=True)
        if len(windows) <= self.n_components:
            raise ValueError("Число обучающих окон должно превышать число компонент.")
        self.shape_ = windows.shape[1:]
        self.n_fit_windows_ = len(windows)
        times: dict[str, float] = {}
        started = perf_counter()
        if self.kind == "rocket":
            from sktime.transformations.rocket import Rocket

            self.rocket_ = Rocket(
                num_kernels=self.n_kernels,
                normalise=False,
                n_jobs=self.n_jobs,
                random_state=self.seed,
            ).fit(self._panel_array(windows))
        times["raw_fit_seconds"] = perf_counter() - started
        started = perf_counter()
        raw = self._raw_transform(windows)
        times["raw_transform_seconds"] = perf_counter() - started
        self.n_raw_features_ = raw.shape[1]
        started = perf_counter()
        self.keep_mask_ = np.ptp(raw, axis=0) > 0
        self.n_kept_features_ = int(self.keep_mask_.sum())
        if self.n_kept_features_ < self.n_components:
            raise ValueError("После удаления констант недостаточно признаков для PCA.")
        self.scaler_ = StandardScaler().fit(raw[:, self.keep_mask_])
        scaled = self.scaler_.transform(raw[:, self.keep_mask_])
        times["feature_scaling_seconds"] = perf_counter() - started
        started = perf_counter()
        self.pca_ = PCA(
            n_components=self.n_components,
            svd_solver="full",
            whiten=False,
            random_state=self.seed,
        ).fit(scaled)
        times["pca_fit_seconds"] = perf_counter() - started
        tolerance = (
            np.finfo(scaled.dtype).eps
            * max(scaled.shape)
            * self.pca_.singular_values_[0]
        )
        if self.pca_.singular_values_[-1] <= tolerance:
            raise ValueError("Ранг обучающей матрицы меньше числа компонент PCA.")
        started = perf_counter()
        result = self.pca_.transform(scaled)
        times["pca_transform_seconds"] = perf_counter() - started
        if not np.isfinite(result).all():
            raise ValueError("PCA вернул NaN или Inf.")
        self.fit_timings_ = times
        self.explained_variance_ratio_ = self.pca_.explained_variance_ratio_.copy()
        return result.astype(np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Применить зафиксированные преобразования без повторной подгонки."""
        if not hasattr(self, "fit_timings_"):
            raise RuntimeError("Сначала выполните fit_transform на нормальном Train.")
        windows = self._validate(X, training=False)
        if not len(windows):
            self.last_transform_timings_ = {
                "raw_transform_seconds": 0.0,
                "feature_scaling_seconds": 0.0,
                "pca_transform_seconds": 0.0,
            }
            return np.empty((0, self.n_components), dtype=np.float32)
        times: dict[str, float] = {}
        started = perf_counter()
        raw = self._raw_transform(windows)
        times["raw_transform_seconds"] = perf_counter() - started
        started = perf_counter()
        scaled = self.scaler_.transform(raw[:, self.keep_mask_])
        times["feature_scaling_seconds"] = perf_counter() - started
        started = perf_counter()
        result = self.pca_.transform(scaled)
        times["pca_transform_seconds"] = perf_counter() - started
        if not np.isfinite(result).all():
            raise ValueError("Преобразование вернуло NaN или Inf.")
        self.last_transform_timings_ = times
        return result.astype(np.float32)

    def metadata(self) -> dict[str, object]:
        """Паспорт фактически обученного представления."""
        if not hasattr(self, "fit_timings_"):
            raise RuntimeError("Представление ещё не обучено.")
        return {
            "kind": self.kind,
            "n_kernels": self.n_kernels if self.kind == "rocket" else None,
            "n_fit_windows": self.n_fit_windows_,
            "n_raw_features": self.n_raw_features_,
            "n_kept_features": self.n_kept_features_,
            "n_components": self.n_components,
            "seed": self.seed,
            "n_jobs": self.n_jobs,
            "rocket_normalise": False,
            "pca_whiten": False,
            "explained_variance_ratio": self.explained_variance_ratio_.tolist(),
            "fit_timings_seconds": self.fit_timings_.copy(),
        }
