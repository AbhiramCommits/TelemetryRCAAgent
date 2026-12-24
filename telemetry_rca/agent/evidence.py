"""What the agent may look at: read-only questions about the telemetry around one incident.

A value is compared with the same service shortly before the incident. The score is the
distance from that median in robust standard deviations, with a floor of 5 % of the median so
that a metric that hardly moved cannot get a huge score.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.stats import spearmanr

from telemetry_rca.store.base import TelemetryStore

LIMIT = 4.0


@dataclass(frozen=True)
class Scene:
    """One incident: compare ``[ref_start, start)`` with ``[start, now)``."""

    store: TelemetryStore
    graph: nx.DiGraph
    metrics: tuple[str, ...]  # feature names, for example "cpu_mean"
    ref_start: int
    start: int
    now: int
    window_s: int = 60


@dataclass(frozen=True)
class Change:
    entity: str
    metric: str
    before: float
    after: float
    score: float
    onset_s: int | None  # seconds after the incident start at which it left the normal range


def changes(scene: Scene, entity: str) -> list[Change]:
    """Every metric of a service, the most unusual first."""
    before = scene.store.read_windows(entity, scene.ref_start, scene.start)
    after = scene.store.read_windows(entity, scene.start, scene.now)
    out = []
    for metric in scene.metrics:
        old = np.array([w.features[metric] for w in before if metric in w.features])
        new = [(w.ts, w.features[metric]) for w in after if metric in w.features]
        if len(old) < 5 or not new:
            continue
        median = float(np.median(old))
        spread = 1.4826 * float(np.median(np.abs(old - median)))
        scale = max(spread, 0.05 * abs(median), 1e-6)
        z = np.array([(value - median) / scale for _, value in new])
        # The median of the upper half ignores a single odd window.
        strongest = z[np.argsort(-np.abs(z))[: max(1, len(z) // 2)]]
        score = float(np.median(strongest))
        over = np.flatnonzero(np.abs(z) > LIMIT)
        onset = int(new[over[0]][0] - scene.start) if len(over) else None
        level = float(np.median([value for _, value in new]))
        out.append(Change(entity, metric, median, level, score, onset))
    return sorted(out, key=lambda c: -abs(c.score))


def _number(value: float) -> float:
    return float(f"{value:.3g}")


def _describe(change: Change) -> dict:
    return {
        "metric": change.metric.removesuffix("_mean"),
        "before": _number(change.before),
        "now": _number(change.after),
        "score": round(change.score, 1),
        "first_unusual_after_s": change.onset_s,
    }


def overview(scene: Scene) -> list[dict]:
    """The strongest change of every service, the most unusual service first."""
    rows = []
    for entity in sorted(scene.graph.nodes):
        found = changes(scene, entity)
        if found:
            rows.append({"service": entity, **_describe(found[0])})
    return sorted(rows, key=lambda r: -abs(r["score"]))


def service_metrics(scene: Scene, service: str) -> list[dict]:
    return [_describe(c) for c in changes(scene, service)]


def service_logs(scene: Scene, service: str) -> list[dict]:
    """Message templates whose rate changed most, per ten minutes before and now."""
    totals: dict[tuple, list[float]] = {}
    spans = ((scene.ref_start, scene.start), (scene.start, scene.now))
    for side, (t0, t1) in enumerate(spans):
        for row in scene.store.read_logs(service, t0, t1):
            pair = totals.setdefault((row.level, row.message), [0.0, 0.0])
            pair[side] += row.count * 600 / (t1 - t0)
    ranked = sorted(totals.items(), key=lambda kv: -abs(kv[1][1] - kv[1][0]))
    return [
        {"level": level, "message": message[:120], "before": _number(old), "now": _number(new)}
        for (level, message), (old, new) in ranked[:6]
    ]


def dependencies(scene: Scene, service: str) -> dict:
    return {
        "calls": sorted(scene.graph.successors(service)),
        "called_by": sorted(scene.graph.predecessors(service)),
    }


def correlation(scene: Scene, service: str, other: str) -> dict:
    """Rank correlation between the most unusual metric of two services, with the best lag."""
    pair = []
    for entity in (service, other):
        found = changes(scene, entity)
        if not found:
            return {"error": f"no data for {entity}"}
        rows = scene.store.read_windows(entity, scene.ref_start, scene.now)
        values = {w.ts: w.features[found[0].metric] for w in rows if found[0].metric in w.features}
        pair.append((found[0].metric.removesuffix("_mean"), values))
    (name_a, a), (name_b, b) = pair
    best = (0.0, 0)
    for lag in range(-3, 4):
        shared = [t for t in a if t + lag * scene.window_s in b]
        if len(shared) >= 10:
            left = [a[t] for t in shared]
            right = [b[t + lag * scene.window_s] for t in shared]
            rho = float(spearmanr(left, right).statistic)
            if np.isfinite(rho) and abs(rho) > abs(best[0]):
                best = (rho, lag)
    return {
        "metrics": [name_a, name_b],
        "correlation": round(best[0], 2),
        f"{other}_later_by_s": best[1] * scene.window_s,
    }


TOOLS = {
    "service_metrics": (service_metrics, ("service",)),
    "service_logs": (service_logs, ("service",)),
    "dependencies": (dependencies, ("service",)),
    "correlation": (correlation, ("service", "other")),
}


def call_tool(scene: Scene, name: str, args: dict) -> object:
    """Run a tool for a language model: a bad request gives an error text, not an exception."""
    if name not in TOOLS:
        return {"error": f"unknown tool {name!r}; use one of {sorted(TOOLS)}"}
    function, wanted = TOOLS[name]
    missing = [key for key in wanted if args.get(key) not in scene.graph]
    if missing:
        return {"error": f"{', '.join(missing)} must be one of {sorted(scene.graph.nodes)}"}
    return function(scene, *(args[key] for key in wanted))
