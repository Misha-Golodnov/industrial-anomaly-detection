"""Causal multiscale tests of directional changes in forecast errors."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

from industrial_novelty.models.innovation import lagged, moving_mean
from industrial_novelty.models.subspace import tail_scale


class ChangeForecast:
    """Predict a change from an older anchor and its causal lagged context."""

    def __init__(self, horizons=(1, 8, 24), lags=(0, 1, 3, 7, 15), *, warmup=None):
        self.horizons = horizons
        self.lags = lags
        first_valid = max(horizons) + max(lags)
        self.warmup = first_valid if warmup is None else warmup
        if self.warmup < first_valid:
            raise ValueError(
                "Warmup cannot be shorter than the longest horizon and lag."
            )

    def _design(self, runs):
        # Each row is anchored at t. No input at t+h is used to predict t+h.
        lag = max(self.lags)
        stop = runs.shape[1] - min(self.horizons)
        return np.concatenate(
            [runs[:, lag - offset : stop - offset] for offset in self.lags],
            axis=-1,
        )

    def fit(self, runs):
        design = self._design(runs)
        lag = max(self.lags)
        anchor = runs[:, lag:]
        self.models = []
        for horizon in self.horizons:
            delta = anchor[:, horizon:] - anchor[:, :-horizon]
            x = design[:, : delta.shape[1]]
            model = Ridge(alpha=100.0).fit(
                x.reshape(-1, x.shape[-1]), delta.reshape(-1, delta.shape[-1])
            )
            self.models.append(model)
        return self

    def residuals(self, runs):
        design = self._design(runs)
        parts = []
        for horizon, model in zip(self.horizons, self.models, strict=True):
            start = self.warmup - max(self.lags) - horizon
            stop = start + runs.shape[1] - self.warmup
            x = design[:, start:stop]
            prediction = model.predict(x.reshape(-1, x.shape[-1]))
            actual = runs[:, self.warmup :] - runs[:, self.warmup - horizon : -horizon]
            parts.append(actual - prediction.reshape(actual.shape))
        return np.concatenate(parts, axis=-1)


class VARForecast:
    """Regularized VAR with a matched independent autoregression control."""

    def __init__(self, *, order=4, independent=False):
        self.warmup = order
        self.independent = independent

    def fit(self, runs):
        x = lagged(runs, self.warmup)
        target = runs[:, self.warmup :]
        if self.independent:
            self.models = [
                Ridge(alpha=100.0).fit(
                    x[:, :, i :: runs.shape[-1]].reshape(-1, self.warmup),
                    target[:, :, i].ravel(),
                )
                for i in range(runs.shape[-1])
            ]
        else:
            self.model = Ridge(alpha=100.0).fit(
                x.reshape(-1, x.shape[-1]), target.reshape(-1, target.shape[-1])
            )
        return self

    def residuals(self, runs):
        x = lagged(runs, self.warmup)
        target = runs[:, self.warmup :]
        if self.independent:
            predict = np.column_stack(
                [
                    model.predict(x[:, :, i :: runs.shape[-1]].reshape(-1, self.warmup))
                    for i, model in enumerate(self.models)
                ]
            )
        else:
            predict = self.model.predict(x.reshape(-1, x.shape[-1]))
        return target - predict.reshape(target.shape)


def _rows(values):
    return values.reshape(-1, values.shape[-1])


def _covariance_metric(rows):
    model = LedoitWolf().fit(rows)
    eigenvalues, vectors = np.linalg.eigh(model.covariance_)
    return model.location_, vectors / np.sqrt(np.maximum(eigenvalues, 1e-5))


def _cusum(values, allowance):
    """Two-sided Page CUSUM. Its effective lookback resets at each running minimum."""
    states = []
    for direction in (1, -1):
        accumulated = np.cumsum(direction * values - allowance, axis=1)
        minimum = np.minimum(np.minimum.accumulate(accumulated, axis=1), 0)
        states.append(accumulated - minimum)
    return np.maximum(*states)


class ResidualMonitor:
    def __init__(self, forecaster, *, widths=(8, 16, 32, 64), auxiliary=True):
        self.forecaster = forecaster
        self.widths = widths
        self.auxiliary = auxiliary

    def fit(self, fit, reference):
        warmup = self.forecaster.warmup
        if fit.shape[1] <= warmup or reference.shape[1] < warmup + max(self.widths):
            raise ValueError(
                "Normal sequences must cover the predictor and scan warmup."
            )
        self.forecaster.fit(fit)
        residuals = self.forecaster.residuals(reference)
        pooled = _rows(residuals)
        self.center = np.median(pooled, axis=0)
        self.scale = np.maximum(
            1.4826 * np.median(abs(pooled - self.center), axis=0), 0.005
        )
        z = (residuals - self.center) / self.scale
        self.error_center, self.error_whitener = _covariance_metric(_rows(z))
        self.stats = {}
        self.tails = {}
        if self.auxiliary:
            self.adaptive_whitener = self.error_whitener @ self.error_whitener.T
            projected = (z - self.error_center) @ self.adaptive_whitener
            self.adaptive_scale = np.maximum(_rows(projected).std(axis=0), 0.01)
        self._evaluate(z, fit=True)
        return self

    def _stats(self, x, key, fit):
        if fit:
            rows = _rows(x)
            center = rows.mean(axis=0)
            scale = np.maximum(rows.std(axis=0), 0.01)
            location, whitener = _covariance_metric((rows - center) / scale)
            self.stats[key] = (center, scale, location, whitener)
        center, scale, location, whitener = self.stats[key]
        diagonal = (x - center) / scale
        return diagonal, (diagonal - location) @ whitener

    def _evaluate(self, z, *, fit):
        names = (
            ("diagonal", "precision", "adaptive", "energy")
            if self.auxiliary
            else ("diagonal", "precision")
        )
        result = {name: np.zeros(z.shape[:2]) for name in names} if not fit else {}

        def extend(name, key, values):
            key = (name, key)
            if fit:
                self.tails[key] = tail_scale(values.ravel(), 0.01)
                return
            target = result[name][:, -values.shape[1] :]
            np.maximum(target, values / self.tails[key], out=target)

        for width in self.widths:
            if width > z.shape[1]:
                continue
            diagonal, joint = self._stats(moving_mean(z, width), ("mean", width), fit)
            extend("diagonal", width, (diagonal**2).max(axis=-1))
            extend("precision", width, (joint**2).mean(axis=-1))
        if self.auxiliary:
            projected = (
                (z - self.error_center) @ self.adaptive_whitener
            ) / self.adaptive_scale
            state = _cusum(np.clip(projected, -5, 5), allowance=0.20)
            extend("adaptive", 0, state.max(axis=-1))
            errors = (z - self.error_center) @ self.error_whitener
            for width in self.widths:
                if width > z.shape[1]:
                    continue
                moment = np.log(0.05 + moving_mean(np.minimum(errors**2, 25), width))
                diagonal, _ = self._stats(moment, ("energy", width), fit)
                extend("energy", width, (diagonal**2).max(axis=-1))
        return result

    def score(self, runs):
        if runs.shape[1] <= self.forecaster.warmup:
            raise ValueError("Sequences must cover the predictor warmup.")
        z = (self.forecaster.residuals(runs) - self.center) / self.scale
        return {
            key: np.pad(values, ((0, 0), (self.forecaster.warmup, 0)))
            for key, values in self._evaluate(z, fit=False).items()
        }


class ScoreFusion:
    """Dependence-adjusted upper-tail evidence with extrapolating log scores."""

    def fit(self, scores):
        values = np.column_stack([x.ravel() for x in scores])
        self.center = np.median(values, axis=0)
        self.scale = np.maximum(np.quantile(values, 0.99, axis=0) - self.center, 1e-8)
        tails = self._tails(values)
        # Fit the actual transformed scores, including right-tail dependence.
        self.location, self.whitener = _covariance_metric(tails)
        self.rank_correlation = np.corrcoef(rankdata(values, axis=0), rowvar=False)
        return self

    def _tails(self, values):
        return np.log1p(np.maximum((values - self.center) / self.scale, 0))

    def score(self, scores):
        tails = self._tails(np.stack(scores, axis=-1))
        whitened = (tails - self.location) @ self.whitener
        # A tail cannot alert if every branch has at most typical evidence.
        return (whitened**2).sum(axis=-1) * (tails.max(axis=-1) > self.location.max())

    def max_score(self, scores):
        return self._tails(np.stack(scores, axis=-1)).max(axis=-1)
