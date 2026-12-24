import networkx as nx
import numpy as np
import pytest

from telemetry_rca.agent.evidence import Scene
from telemetry_rca.store.base import LogCount, Window
from telemetry_rca.store.sqlite_store import SQLiteStore


@pytest.fixture
def scene() -> Scene:
    """web -> api -> db. The database breaks at t = 3600, api follows, web hardly notices."""
    store, rng = SQLiteStore(), np.random.default_rng(0)
    for name, slow, late in (("web", 1.1, 180), ("api", 3.0, 60), ("db", 6.0, 0)):
        rows = []
        for ts in range(0, 4800, 60):
            broken = ts >= 3600 + late
            latency = 20 * (slow if broken else 1) + rng.normal(0, 0.5)
            cpu = 90.0 if broken and name == "db" else 30 + rng.normal(0, 1)
            rows.append(Window(name, ts, {"latency_mean": latency, "cpu_mean": cpu}))
        store.write_windows(rows)
    store.write_logs([LogCount("db", ts, 7, "ERROR", "Disk full", 5) for ts in (3600, 3660)])
    graph = nx.DiGraph([("web", "api"), ("api", "db")])
    return Scene(store, graph, ("cpu_mean", "latency_mean"), 0, 3600, 4800)
