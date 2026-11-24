"""Temporal denoising autoencoder and one-step causal TCN novelty detectors."""

import numpy as np

from industrial_novelty.models.base import NoveltyDetector
from industrial_novelty.models.neural import _torch


def _autoencoder(channels, length):
    torch = _torch()
    nn = torch.nn
    compressed = (length + 3) // 4
    return nn.Sequential(
        nn.Conv1d(channels, 32, kernel_size=5, stride=2, padding=2),
        nn.SiLU(),
        nn.Conv1d(32, 16, kernel_size=3, stride=2, padding=1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(16 * compressed, 16),
        nn.Linear(16, 32 * compressed),
        nn.Unflatten(1, (32, compressed)),
        nn.SiLU(),
        nn.ConvTranspose1d(32, 32, kernel_size=4, stride=2, padding=1),
        nn.SiLU(),
        nn.ConvTranspose1d(32, channels, kernel_size=4, stride=2, padding=1),
    )


def _forecaster(channels):
    torch = _torch()
    nn = torch.nn

    class CausalResidual(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.pad = nn.ConstantPad1d((2 * dilation, 0), 0)
            self.conv = nn.Conv1d(32, 32, kernel_size=3, dilation=dilation)

        def forward(self, x):
            return x + torch.nn.functional.silu(self.conv(self.pad(x)))

    return nn.Sequential(
        nn.Conv1d(channels, 32, kernel_size=1),
        *(CausalResidual(dilation) for dilation in (1, 2, 4)),
        nn.Conv1d(32, channels, kernel_size=1),
    )


class TemporalNeuralIndex(NoveltyDetector):
    """Train on normal windows and score errors available as of the window end."""

    def __init__(self, kind, *, epochs=12, seed=0, batch_size=128):
        if kind not in ("autoencoder", "tcn"):
            raise ValueError(f"Unknown temporal network: {kind}")
        self.kind, self.epochs, self.seed = kind, epochs, seed
        self.batch_size = batch_size

    def _errors(self, values, *, noise=None):
        if self.kind == "autoencoder":
            inputs = values if noise is None else values + noise
            return values - self.model_(inputs)[..., : values.shape[-1]]
        previous = values[..., :-1]
        delta = self.model_(previous)
        # The receptive field is 15; discard the part dependent on padding.
        return (values[..., 1:] - previous - delta)[..., 14:]

    def _tensor(self, X):
        if X.shape[1:] != self.shape_ or not np.isfinite(X).all():
            raise ValueError(
                "Expected finite windows with the fitted length and channels."
            )
        return _torch().from_numpy(
            np.ascontiguousarray(X.transpose(0, 2, 1), dtype=np.float32)
        )

    def fit_windows(self, X):
        torch = _torch()
        length, channels = self.shape_ = X.shape[1:]
        if self.kind == "tcn" and length < 16:
            raise ValueError("TCN scoring requires at least 16 samples.")
        data = self._tensor(X)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.model_ = (
                _autoencoder(channels, length)
                if self.kind == "autoencoder"
                else _forecaster(channels)
            )
            optimizer = torch.optim.AdamW(self.model_.parameters(), lr=0.002)
            generator = torch.Generator().manual_seed(self.seed)
            self.losses_ = []
            self.model_.train()
            for _ in range(self.epochs):
                total = 0.0
                for index in torch.randperm(len(data), generator=generator).split(
                    self.batch_size
                ):
                    batch = data[index]
                    noise = (
                        0.08 * torch.randn(batch.shape, generator=generator)
                        if self.kind == "autoencoder"
                        else None
                    )
                    errors = self._errors(batch, noise=noise)
                    loss = errors.square().mean()
                    if not torch.isfinite(loss):
                        raise ValueError(
                            "Temporal model training produced a nonfinite loss."
                        )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 5.0)
                    optimizer.step()
                    total += float(loss.detach()) * len(batch)
                self.losses_.append(total / len(data))
        self.model_.eval()
        with torch.inference_mode():
            mean_square = torch.cat(
                [
                    self._errors(batch).square().mean(dim=-1)
                    for batch in data.split(self.batch_size)
                ]
            )
        self.scale_ = mean_square.mean(dim=0).clamp_min(1e-4)

    def anomaly_score(self, X):
        if not hasattr(self, "scale_"):
            raise RuntimeError("Fit the temporal novelty detector before scoring.")
        if not len(X):
            return np.empty(0)
        torch = _torch()
        data = self._tensor(X)
        with torch.inference_mode():
            values = [
                (self._errors(batch).square().mean(dim=-1) / self.scale_)
                .mean(dim=-1)
                .numpy()
                for batch in data.split(self.batch_size)
            ]
        return np.concatenate(values)
