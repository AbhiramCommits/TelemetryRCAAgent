import networkx as nx
import numpy as np
import pytest

from telemetry_rca.ingest.windows import log_windows, metric_windows
from telemetry_rca.simulate.generator import START_TS, generate
from telemetry_rca.simulate.topology import build_topology


@pytest.fixture(scope="module")
def data():
    return generate(days=3, faults=10, clean_days=1, seed=1)


def test_same_seed_gives_the_same_data(data):
    again = generate(days=3, faults=10, clean_days=1, seed=1)
    assert data[0].equals(again[0]) and data[1].equals(again[1]) and data[2] == again[2]


def test_faults_do_not_overlap_and_leave_the_first_days_clean(data):
    faults = data[2]["faults"]
    assert faults[0]["start"] >= START_TS + 86_400
    assert all(a["end"] < b["start"] for a, b in zip(faults, faults[1:], strict=False))
    assert all(
        s["end"] < f["start"] or s["start"] > f["end"] for s in data[2]["surges"] for f in faults
    )


def test_a_fault_reaches_callers_but_not_what_the_service_calls(data):
    metrics, _, labels = data
    graph = build_topology()
    latency = metrics[metrics["metric"] == "latency_p99"]
    fault = max(
        (f for f in labels["faults"] if f["type"] == "dependency_latency"),
        key=lambda f: f["severity"],
    )

    def rise(entity):
        rows = latency[latency["entity"] == entity]
        inside = rows[(rows["ts"] > fault["start"] + 600) & (rows["ts"] < fault["end"])]
        before = rows[(rows["ts"] > fault["start"] - 1800) & (rows["ts"] < fault["start"])]
        return inside["value"].mean() / before["value"].mean()

    assert rise(fault["root"]) > 1.3
    for entity in nx.descendants(graph, fault["root"]):
        assert rise(entity) == pytest.approx(1, abs=0.15)


def test_windows(data):
    metrics, logs, _ = data
    windows = metric_windows(metrics)
    assert len(windows) == 3 * 1440 * 11
    row = windows.iloc[100]
    raw = metrics[
        (metrics["entity"] == row["entity"])
        & (metrics["metric"] == "cpu")
        & (metrics["ts"] // 60 * 60 == row["ts"])
    ]["value"]
    assert row["cpu_mean"] == pytest.approx(raw.mean())
    assert row["cpu_std"] == pytest.approx(np.std(raw, ddof=1))
    assert log_windows(logs)["count"].sum() == len(logs)
