"""Scores for root-cause rankings."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def _rate(hits: list[bool], seed: int = 0) -> dict:
    """Share of hits with a 95 % bootstrap interval."""
    values = np.array(hits, float)
    draws = np.random.default_rng(seed).choice(values, (10_000, len(values))).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"rate": float(values.mean()), "low": float(low), "high": float(high)}


def score(rows: list[dict]) -> dict:
    """``rows`` hold ``root`` (None for a false alarm), ``type``, ``fault`` and ``ranking``."""
    real = [r for r in rows if r["root"]]
    top1 = [r["ranking"][:1] == [r["root"]] for r in real]
    top3 = [r["root"] in r["ranking"][:3] for r in real]
    kinds = defaultdict(list)
    for row, hit in zip(real, top1, strict=True):
        kinds[row["type"]].append(hit)
    out = {
        "faults": len(real),
        "top1": _rate(top1),
        "top3": _rate(top3),
        "top1_by_type": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(kinds.items())},
        "unanswered": sum(r["fault"] is None for r in rows),
    }
    false_alarms = [r for r in rows if not r["root"]]
    if false_alarms:
        out["false_alarms"] = len(false_alarms)
        out["false_alarms_recognised"] = sum(r["fault"] is False for r in false_alarms)
        out["faults_dismissed"] = sum(r["fault"] is False for r in real)
    return out
