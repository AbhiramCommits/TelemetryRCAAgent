"""Causal convolutional network that predicts the next window from the last 32."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

HISTORY = 32


class Forecaster(nn.Module):
    def __init__(self, metrics: int, hidden: int = 32) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = metrics
        for dilation in (1, 2, 4, 8):  # sees 1 + 2 * (1 + 2 + 4 + 8) = 31 windows
            pad = nn.ConstantPad1d((2 * dilation, 0), 0.0)
            layers += [pad, nn.Conv1d(width, hidden, 3, dilation=dilation), nn.ReLU()]
            width = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv1d(hidden, metrics, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is (batch, time, metrics); output t is the forecast for t + 1."""
        return self.head(self.body(x.transpose(1, 2))).transpose(1, 2)


def _clean(z: np.ndarray) -> torch.Tensor:
    """Limit extreme scores so that one outlier does not dominate the forecast."""
    series = np.clip(np.nan_to_num(z), -10, 10).transpose(1, 0, 2)
    return torch.from_numpy(series.astype(np.float32))


def train(z: np.ndarray, steps: int = 600, seed: int = 0) -> Forecaster:
    """Fit on seasonal scores (time x service x metric); services share the weights."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    series = _clean(z)
    model = Forecaster(series.shape[2])
    optimiser = torch.optim.Adam(model.parameters(), lr=2e-3)
    length = 4 * HISTORY
    for _ in range(steps):
        who = rng.integers(0, series.shape[0], 32)
        when = rng.integers(0, series.shape[1] - length - 1, 32)
        batch = torch.stack([series[e, t : t + length + 1] for e, t in zip(who, when, strict=True)])
        guess = model(batch[:, :-1])
        loss = nn.functional.huber_loss(guess[:, HISTORY:], batch[:, 1 + HISTORY :])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model.eval()


@torch.no_grad()
def residuals(model: Forecaster, z: np.ndarray) -> np.ndarray:
    """Actual minus forecast, in the units of ``z``; the first windows have no forecast."""
    series = _clean(z)
    forecast = model(series[:, :-1]).numpy().transpose(1, 0, 2)
    out = np.zeros_like(z)
    out[1:] = z[1:] - forecast
    out[:HISTORY] = 0.0
    return out
