"""Research transforms and alternative heads for ROCKET-family features."""

from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from industrial_novelty.models.base import NoveltyDetector
from industrial_novelty.models.kernels import KernelBank
from industrial_novelty.models.minirocket import MiniRocketNoveltyIndex


class RocketFeatures:
    def __init__(self, kind, count, *, seed=0, jobs=4):
        self.kind, self.count, self.seed, self.jobs = kind, count, seed, jobs

    @staticmethod
    def _aeon_input(windows):
        return np.ascontiguousarray(windows.transpose(0, 2, 1), dtype=np.float32)

    def fit_transform(self, windows):
        if self.kind == "mini":
            self.transformer = MiniRocketNoveltyIndex(
                n_kernels=self.count,
                max_train_windows=None,
                seed=self.seed,
                n_jobs=self.jobs,
            )
            return self.transformer.fit_transform_features(windows)
        if self.kind == "valid_ppv":
            self.transformer = KernelBank(
                n_features=self.count, seed=self.seed, chunk_size=128
            )
            self.transformer.fit(windows)
        else:
            from aeon.transformations.collection.convolution_based import (
                MultiRocket,
                Rocket,
            )

            transformer = {"multi": MultiRocket, "rocket": Rocket}[self.kind]
            self.transformer = transformer(
                n_kernels=self.count,
                random_state=self.seed,
                n_jobs=self.jobs,
                normalise=False,
            ).fit(self._aeon_input(windows))
        return self.transform(windows)

    def transform(self, windows):
        if self.kind == "mini":
            return self.transformer.transform_features(windows)
        if self.kind == "valid_ppv":
            return self.transformer.transform(windows)[:, : self.transformer.n_features]
        return np.asarray(
            self.transformer.transform(self._aeon_input(windows)), dtype=np.float32
        )


class NoveltyHead:
    def __init__(self, kind, *, seed=0):
        self.kind, self.seed = kind, seed

    def fit(self, features):
        self.scaler = StandardScaler().fit(features)
        self.scaler.scale_ = np.maximum(self.scaler.scale_, 1e-5)
        z = self.scaler.transform(features)
        if self.kind == "iforest":
            self.model = IsolationForest(
                n_estimators=128, random_state=self.seed, n_jobs=4
            )
        elif self.kind == "lof":
            self.model = LocalOutlierFactor(
                n_neighbors=min(35, len(z) - 1), novelty=True
            )
        elif self.kind == "mahalanobis":
            self.model = LedoitWolf()
        else:
            raise ValueError(f"Unknown novelty head: {self.kind}")
        self.model.fit(z)
        return self

    def score(self, features):
        z = self.scaler.transform(features)
        if self.kind == "mahalanobis":
            centered = z - self.model.location_
            return np.sum((centered @ self.model.precision_) * centered, axis=1)
        return -self.model.score_samples(z)


def add_window_moments(features, windows):
    return np.column_stack([features, windows.mean(axis=1), windows.std(axis=1)])


class RocketNovelty(NoveltyDetector):
    def __init__(self, kind, count, *, head="mahalanobis", seed=0, jobs=4):
        self.features = RocketFeatures(kind, count, seed=seed, jobs=jobs)
        self.head = NoveltyHead(head, seed=seed)

    def fit_windows(self, X):
        self.head.fit(self.features.fit_transform(X))

    def anomaly_score(self, X):
        if not len(X):
            return np.empty(0)
        return self.head.score(self.features.transform(X))
