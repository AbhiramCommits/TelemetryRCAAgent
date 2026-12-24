"""Read stored windows into one array: time x service x metric."""

from __future__ import annotations

import numpy as np

from telemetry_rca.config import METRICS, WINDOW_S
from telemetry_rca.store.base import TelemetryStore


def load_means(
    store: TelemetryStore, entities: list[str], t0: int, t1: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return window start times and the metric means; a missing window is NaN."""
    ts = np.arange(t0, t1, WINDOW_S)
    values = np.full((len(ts), len(entities), len(METRICS)), np.nan)
    for e, entity in enumerate(entities):
        for window in store.read_windows(entity, t0, t1):
            row = (window.ts - t0) // WINDOW_S
            values[row, e] = [window.features.get(f"{m}_mean", np.nan) for m in METRICS]
    return ts, values
