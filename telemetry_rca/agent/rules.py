"""Root-cause rankings without a language model: the baselines the agent has to beat."""

from __future__ import annotations

import math

import networkx as nx

from telemetry_rca.agent.evidence import LIMIT, Scene, changes, overview

LOAD = ("throughput", "workload")
RESOURCE = ("cpu", "mem", "diskio", "socket")


def _kind(metric: str, names: tuple[str, ...]) -> bool:
    return any(metric.startswith(name) for name in names)


def loudest(scene: Scene) -> dict:
    """The services with the strongest change, whatever changed and whoever calls whom."""
    ranking = [row["service"] for row in overview(scene)][:3]
    return {"fault": True, "ranking": ranking, "reason": "loudest", "steps": []}


def rank(scene: Scene) -> dict:
    """A service is suspect if it is unusual and nothing it calls is unusual.

    Points: the logarithm of its strongest score, 2 when no service it depends on is unusual,
    1 when one of its own resources (CPU, memory, disk, sockets) is unusual.
    """
    found = {entity: changes(scene, entity) for entity in scene.graph.nodes}
    unusual = {
        entity: [c for c in rows if abs(c.score) > LIMIT and not _kind(c.metric, LOAD)]
        for entity, rows in found.items()
    }
    more_load = [
        any(_kind(c.metric, LOAD) and c.score > LIMIT for c in rows) for rows in found.values()
    ]
    trouble = any(
        not _kind(c.metric, RESOURCE) and c.score > LIMIT for rows in unusual.values() for c in rows
    )
    scores = {}
    for entity, rows in found.items():
        strongest = max((abs(c.score) for c in rows if not _kind(c.metric, LOAD)), default=0.0)
        points = math.log1p(strongest)
        if unusual[entity]:
            below = nx.descendants(scene.graph, entity)
            points += 2.0 * (not any(unusual[name] for name in below))
            points += 1.0 * any(_kind(c.metric, RESOURCE) for c in unusual[entity])
        scores[entity] = points
    ranking = sorted(scores, key=lambda e: (-scores[e], e))
    surge = sum(more_load) > len(more_load) / 2 and not trouble
    return {"fault": not surge, "ranking": ranking[:3], "reason": "rule", "steps": []}
