"""Turn window scores into alerts and incidents."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from telemetry_rca.config import WINDOW_S
from telemetry_rca.detect.baseline import SeasonalBaseline
from telemetry_rca.detect.model import Forecaster, residuals, train

RUN = 2  # windows in a row that must be over the threshold
JOIN_S = 600  # alerts closer than this belong to one incident
MODES = ("baseline", "forecast", "combined")


@dataclass
class Incident:
    start: int  # start of the first window over the threshold
    detected: int  # end of the window that completed the run
    end: int
    entities: list[str]


def find_incidents(over: np.ndarray, ts: np.ndarray, entities: list[str]) -> list[Incident]:
    """``over`` is time x service. Alerts of all services within ``JOIN_S`` are one incident."""
    run = over.copy()
    for step in range(1, RUN):
        run[step:] &= over[:-step]
        run[:step] = False
    incidents: list[Incident] = []
    for row in np.flatnonzero(run.any(axis=1)):
        names = [entities[e] for e in np.flatnonzero(run[row])]
        first, now = int(ts[row]) - (RUN - 1) * WINDOW_S, int(ts[row]) + WINDOW_S
        if incidents and first - incidents[-1].end <= JOIN_S:
            last = incidents[-1]
            last.end = now
            last.entities += [n for n in names if n not in last.entities]
        else:
            incidents.append(Incident(first, now, now, names))
    return incidents


class Detector:
    """Thresholds come from fault-free days only, so no label is used to set them."""

    def fit(self, ts: np.ndarray, values: np.ndarray, train_rows: int) -> Detector:
        """Learn from the first ``train_rows`` clean windows, set thresholds on the rest."""
        self.baseline = SeasonalBaseline().fit(ts[:train_rows], values[:train_rows])
        z = self.baseline.z(ts, values)
        self.model: Forecaster = train(z[:train_rows])
        rest = residuals(self.model, z)[train_rows:]
        self.residual_scale = np.maximum(rest.std(axis=0), 1e-6)
        scores = self._raw(ts, values)
        self.thresholds = {
            name: self._quiet_threshold(score[train_rows:], ts[train_rows:])
            for name, score in scores.items()
        }
        return self

    def _raw(self, ts: np.ndarray, values: np.ndarray) -> dict[str, np.ndarray]:
        z = self.baseline.z(ts, values)
        forecast = residuals(self.model, z) / self.residual_scale
        return {
            "baseline": np.nan_to_num(np.abs(z)).max(axis=2),
            "forecast": np.nan_to_num(np.abs(forecast)).max(axis=2),
        }

    @staticmethod
    def _quiet_threshold(score: np.ndarray, ts: np.ndarray) -> float:
        """Smallest threshold (in steps of 0.25) without an alert on the clean days."""
        names = [str(e) for e in range(score.shape[1])]
        threshold = 2.0
        while find_incidents(score > threshold, ts, names):
            threshold += 0.25
        return threshold

    def over(self, ts: np.ndarray, values: np.ndarray, mode: str) -> np.ndarray:
        scores = self._raw(ts, values)
        hits = {name: scores[name] > self.thresholds[name] for name in scores}
        return hits["baseline"] | hits["forecast"] if mode == "combined" else hits[mode]


def score_incidents(incidents: list[Incident], faults: list[dict], grace_s: int = 300) -> dict:
    """An incident is right if it starts during a fault; every fault should have one."""
    delays, wrong, found = {}, [], {}
    for number, incident in enumerate(incidents):
        match = [
            f
            for f in faults
            if incident.detected > f["start"] and incident.start < f["end"] + grace_s
        ]
        if not match:
            wrong.append(number)
        for fault in match:
            if fault["id"] not in found:
                found[fault["id"]] = number
                delays[fault["id"]] = max(incident.detected - fault["start"], 0)
    right = len(incidents) - len(wrong)
    precision = right / len(incidents) if incidents else 0.0
    recall = len(found) / len(faults)
    both = precision + recall
    by_type: dict[str, list[int]] = {}
    for fault in faults:
        by_type.setdefault(fault["type"], []).append(int(fault["id"] in found))
    return {
        "incidents": len(incidents),
        "false_incidents": len(wrong),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / both if both else 0.0,
        "median_delay_s": float(np.median(list(delays.values()))) if delays else None,
        "p90_delay_s": float(np.percentile(list(delays.values()), 90)) if delays else None,
        "found_by_type": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_type.items())},
        "matches": found,
        "unmatched": wrong,
    }
