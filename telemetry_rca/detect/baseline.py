"""How far a value is from what is normal for this service, metric and time of day."""

from __future__ import annotations

import numpy as np

DAY_S = 86_400
SLOT_S = 1800


class SeasonalBaseline:
    """Median and spread per half hour of the day, learned from fault-free days."""

    def fit(self, ts: np.ndarray, values: np.ndarray) -> SeasonalBaseline:
        slots = ts % DAY_S // SLOT_S
        shape = (DAY_S // SLOT_S, *values.shape[1:])
        self.median, self.scale = np.empty(shape), np.empty(shape)
        for slot in range(shape[0]):
            inside = values[slots == slot]
            self.median[slot] = np.nanmedian(inside, axis=0)
            deviation = np.abs(inside - self.median[slot])
            self.scale[slot] = 1.4826 * np.nanmedian(deviation, axis=0)
        self.scale = np.maximum(self.scale, 1e-6)
        return self

    def z(self, ts: np.ndarray, values: np.ndarray) -> np.ndarray:
        slots = ts % DAY_S // SLOT_S
        return (values - self.median[slots]) / self.scale[slots]
