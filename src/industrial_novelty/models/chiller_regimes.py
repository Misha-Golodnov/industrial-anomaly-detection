"""Operating-context adjustment and local calibration for RP-1043 windows."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from industrial_novelty.data.ashrae import CHANNELS, CONTEXT
from industrial_novelty.models.chiller_directions import window_features


def operating_context(windows, *, changes=True, load=False):
    context = windows[:, :, : len(CONTEXT)].astype(float)
    values = [context.mean(axis=1)]
    if changes:
        inlet = context[:, :, 1]
        third = max(inlet.shape[1] // 3, 1)
        values.extend(
            [
                inlet[:, -third:].mean(axis=1) - inlet[:, :third].mean(axis=1),
                np.ptp(inlet, axis=1),
            ]
        )
    if load:
        values.append(
            windows[:, :, CHANNELS.index("TWEI")].mean(axis=1)
            - context[:, :, 0].mean(axis=1)
        )
    return np.column_stack(values)


class RegimeResidual:
    """Share the trend in the mean across modes, pool covariances toward global."""

    def __init__(self, *, kind="raw", changes=True, load=False, clusters=1, seed=0):
        self.kind, self.changes, self.load = kind, changes, load
        self.clusters, self.seed = clusters, seed

    def _context(self, windows):
        return operating_context(windows, changes=self.changes, load=self.load)

    def _target(self, windows):
        target = window_features(windows, self.kind)
        return target[:, len(CONTEXT) :] if self.kind == "raw" else target

    def fit(self, fit, reference):
        c = self._context(fit)
        self.context_scale = StandardScaler().fit(c)
        self.context_scale.scale_ = np.maximum(self.context_scale.scale_, 0.05)
        c = self.context_scale.transform(c)
        y = self._target(fit)
        self.response_scale = np.maximum(y.std(axis=0), 0.01)
        self.mean_model = Ridge(alpha=12.0).fit(c, y / self.response_scale)
        design = np.column_stack([np.ones(len(c)), c])
        self.leverage = np.linalg.inv(
            design.T @ design + 12.0 * np.eye(design.shape[1])
        )
        self.modes = KMeans(
            n_clusters=self.clusters, n_init=10, random_state=self.seed
        ).fit(c)
        ref_context, residual = self._residual(reference)
        modes = self.modes.predict(ref_context)
        covariance = LedoitWolf().fit(residual)
        self.center = covariance.location_
        self.precision = covariance.precision_
        self.local = {}
        for mode in range(self.clusters):
            selected = residual[modes == mode]
            if len(selected) < 12 or self.clusters == 1:
                continue
            local = LedoitWolf().fit(selected)
            weight = len(selected) / (len(selected) + 50)
            center = weight * local.location_ + (1 - weight) * self.center
            matrix = weight * local.covariance_ + (1 - weight) * covariance.covariance_
            self.local[mode] = (center, np.linalg.pinv(matrix, hermitian=True))
        return self

    def _residual(self, windows):
        context = self.context_scale.transform(self._context(windows))
        design = np.column_stack([np.ones(len(context)), context])
        spread = np.sqrt(1 + np.einsum("ni,ij,nj->n", design, self.leverage, design))
        residual = self._target(
            windows
        ) / self.response_scale - self.mean_model.predict(context)
        return context, residual / spread[:, None]

    def score(self, windows):
        context, residual = self._residual(windows)
        modes = self.modes.predict(context)
        values = residual - self.center
        score = np.einsum("ni,ij,nj->n", values, self.precision, values)
        for mode, (center, precision) in self.local.items():
            indices = modes == mode
            values = residual[indices] - center
            score[indices] = np.einsum("ni,ij,nj->n", values, precision, values)
        return np.maximum(score, 0)


class CommissionedResidual:
    """Update the target-band residual center and pool its covariance with source."""

    def __init__(self, source, *, target_weight=0.5):
        self.source, self.target_weight = source, target_weight

    def fit(self, confirmed_normal):
        _, residual = self.source._residual(confirmed_normal)
        target = LedoitWolf().fit(residual)
        self.center = target.location_
        pooled = self.target_weight * target.covariance_ + (
            1 - self.target_weight
        ) * np.linalg.pinv(self.source.precision, hermitian=True)
        self.precision = np.linalg.pinv(pooled, hermitian=True)
        return self

    def score(self, windows):
        _, residual = self.source._residual(windows)
        residual -= self.center
        return np.maximum(
            np.einsum("ni,ij,nj->n", residual, self.precision, residual), 0
        )


class LocalThreshold:
    """Smooth calibration-only local quantiles. Extrapolation uses the pooled cut."""

    def fit(self, context, scores, *, alpha, pooled):
        self.scaler = StandardScaler().fit(context)
        self.scaler.scale_ = np.maximum(self.scaler.scale_, 0.05)
        self.context = self.scaler.transform(context)
        self.scores = np.asarray(scores)
        self.pooled = pooled
        self.alpha = alpha
        return self

    def threshold(self, context):
        query = self.scaler.transform(context)
        distances = np.sum((query[:, None] - self.context[None]) ** 2, axis=-1)
        weight = np.exp(-0.5 * distances)
        total = weight.sum(axis=1)
        order = np.argsort(self.scores)
        cumulative = np.cumsum(weight[:, order], axis=1)
        cut = ((1 - self.alpha) * total)[:, None]
        index = (cumulative < cut).sum(axis=1).clip(max=len(order) - 1)
        local = self.scores[order[index]]
        mix = total / (total + 50)
        return self.pooled + mix * (local - self.pooled)
