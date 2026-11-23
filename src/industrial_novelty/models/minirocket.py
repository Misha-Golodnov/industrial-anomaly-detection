"""Official sktime MiniRocket features with a train-only one-class SVM head."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from industrial_novelty.models.base import NoveltyDetector, check_windows


class MiniRocketNoveltyIndex(NoveltyDetector):
    """Adapt MiniRocket to novelty; consume (cases, time, channels) windows.

    sktime is optional and imported only on fit. Transform/score is batched;
    validation/test never refit the feature map, scaler or SVM. Bigger scores
    mean more anomalous: the sign of sklearn decision_function is reversed.
    """

    def __init__(
        self,
        *,
        n_kernels: int = 1008,
        max_train_windows: int | None = 2048,
        batch_size: int = 256,
        nu: float = 0.05,
        gamma: str | float = "scale",
        standardize: bool = True,
        cache_size_mb: float = 64,
        n_jobs: int = 2,
        seed: int = 0,
    ) -> None:
        if n_kernels < 84 or batch_size < 1:
            raise ValueError("n_kernels must be >=84 and batch_size >=1.")
        if max_train_windows is not None and max_train_windows < 2:
            raise ValueError("max_train_windows must be >=2 or None.")
        if not 0 < nu <= 1 or cache_size_mb <= 0 or n_jobs < 1:
            raise ValueError("Invalid nu, cache size or n_jobs.")
        self.n_kernels = int(n_kernels)
        self.max_train_windows = max_train_windows
        self.batch_size = int(batch_size)
        self.nu = float(nu)
        self.gamma = gamma
        self.standardize = bool(standardize)
        self.cache_size_mb = float(cache_size_mb)
        self.n_jobs = int(n_jobs)
        self.seed = int(seed)

    @staticmethod
    def _panel_array(X: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(X.transpose(0, 2, 1), dtype=np.float32)

    def fit_transform_features(self, X: np.ndarray) -> np.ndarray:
        """Fit MiniRocket on the selected training windows and return raw PPV."""
        from sktime.transformations.rocket import MiniRocketMultivariate

        windows = check_windows(X, allow_empty=False)
        if windows.shape[1] < 9 or not np.isfinite(windows).all():
            raise ValueError("MiniRocket needs finite windows with length >=9.")
        self.shape_ = windows.shape[1:]
        count = len(windows)
        if self.max_train_windows is not None and count > self.max_train_windows:
            indices = np.sort(
                np.random.default_rng(self.seed).choice(
                    count, self.max_train_windows, replace=False
                )
            )
        else:
            indices = np.arange(count)
        self.fit_indices_ = indices
        self.n_train_windows_ = len(indices)
        sample = self._panel_array(windows[indices])
        self.transformer_ = MiniRocketMultivariate(
            num_kernels=self.n_kernels,
            max_dilations_per_kernel=32,
            n_jobs=self.n_jobs,
            random_state=self.seed,
        )
        started = perf_counter()
        self.transformer_.fit(sample)
        self.transform_fit_seconds_ = perf_counter() - started
        features = np.asarray(self.transformer_.transform(sample), dtype=np.float32)
        self.n_features_out_ = int(features.shape[1])
        if hasattr(self, "head_"):
            del self.head_
        return features

    def _scoring_windows(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "transformer_"):
            raise RuntimeError(
                "Fit the MiniRocket feature map before transforming windows."
            )
        windows = check_windows(X, allow_empty=True)
        if windows.shape[1:] != self.shape_ or not np.isfinite(windows).all():
            raise ValueError("Window shape or finite-value check failed.")
        return windows

    def _feature_batches(self, windows: np.ndarray):
        for start in range(0, len(windows), self.batch_size):
            batch = slice(start, start + self.batch_size)
            features = np.asarray(
                self.transformer_.transform(self._panel_array(windows[batch])),
                dtype=np.float32,
            )
            yield batch, features

    def transform_features(self, X: np.ndarray) -> np.ndarray:
        """Read the same fitted representation for alternative novelty heads."""
        windows = self._scoring_windows(X)
        result = np.empty((len(windows), self.n_features_out_), dtype=np.float32)
        for batch, features in self._feature_batches(windows):
            result[batch] = features
        return result

    def fit_feature_head(self, features: np.ndarray) -> MiniRocketNoveltyIndex:
        """Fit the existing SVM on raw training PPV from a shared feature map."""
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import OneClassSVM

        self.scaler_ = StandardScaler() if self.standardize else None
        if self.scaler_ is not None:
            features = self.scaler_.fit_transform(features)
        self.head_ = OneClassSVM(
            kernel="rbf",
            nu=self.nu,
            gamma=self.gamma,
            cache_size=self.cache_size_mb,
            tol=1e-3,
            max_iter=-1,
        )
        started = perf_counter()
        self.head_.fit(features)
        self.svm_fit_seconds_ = perf_counter() - started
        self.n_support_ = len(self.head_.support_)
        return self

    def score_features(self, features: np.ndarray) -> np.ndarray:
        if not hasattr(self, "head_"):
            raise RuntimeError(
                "Fit the One-Class SVM before scoring MiniRocket features."
            )
        if self.scaler_ is not None:
            features = self.scaler_.transform(features)
        return -self.head_.decision_function(features)

    def fit_windows(self, X: np.ndarray) -> None:
        self.fit_feature_head(self.fit_transform_features(X))

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "head_"):
            raise RuntimeError("РЎРЅР°С‡Р°Р»Р° РІС‹Р·РѕРІРёС‚Рµ fit.")
        windows = self._scoring_windows(X)
        result = np.empty(len(windows), dtype=np.float64)
        for batch, features in self._feature_batches(windows):
            result[batch] = self.score_features(features)
        return result
