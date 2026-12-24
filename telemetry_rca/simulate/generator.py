"""Simulated telemetry with labelled faults.

A fault changes the metrics of the service it starts in. Services that call it, directly or
through others, then see slower and failing requests: later and weaker with every hop. The
services it calls are not affected. Some quiet hours also have a harmless surge in traffic, which
raises throughput and CPU everywhere and is not a fault.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from telemetry_rca.config import METRICS
from telemetry_rca.simulate.topology import build_topology, get_entities

START_TS = 1_709_942_400  # midnight UTC
STEP_S = 10
DAY_S = 86_400
FAULT_TYPES = ("cpu_saturation", "memory_leak", "dependency_latency", "packet_loss", "config_error")

NORMAL_LOGS = [
    (1, "INFO", "Processed request"),
    (2, "INFO", "Connection established with client"),
    (3, "WARN", "Slow query"),
    (4, "ERROR", "Client closed connection"),
]
CALLER_LOG = (5, "ERROR", "Upstream request timed out")
ROOT_LOGS = {
    "cpu_saturation": (6, "WARN", "Worker queue is full"),
    "memory_leak": (7, "WARN", "Garbage collection pause over 1 s"),
    "packet_loss": (8, "WARN", "TCP retransmission"),
    "config_error": (9, "FATAL", "Invalid value in configuration"),
}


def plan_faults(days: int, clean_days: int, count: int, rng: np.random.Generator) -> list[dict]:
    """One fault per equal slot after the clean days, so that no two overlap."""
    entities = get_entities()
    slot = (days - clean_days) * DAY_S / count
    faults = []
    for i in range(count):
        duration = int(rng.integers(15, 41)) * 60
        latest = slot - duration - 3600  # leave a quiet hour before the next slot
        start = START_TS + clean_days * DAY_S + i * slot + rng.uniform(0, latest)
        faults.append(
            {
                "id": f"fault-{i:02d}",
                "type": FAULT_TYPES[i % len(FAULT_TYPES)],
                "root": str(rng.choice(entities)),
                "start": int(start),
                "end": int(start) + duration,
                "severity": round(float(rng.uniform(0.05, 0.8)), 3),
            }
        )
    return faults


def plan_surges(first: int, slot: float, count: int, rng: np.random.Generator) -> list[dict]:
    """A traffic surge at the end of every third slot, in the hour kept free of faults."""
    surges = []
    for i in range(0, count, 3):
        start = int(first + (i + 1) * slot - 2700)
        size = round(float(rng.uniform(0.2, 0.6)), 3)
        surges.append({"start": start, "end": start + int(rng.integers(10, 21)) * 60, "size": size})
    return surges


def _apply_fault(
    data: dict[str, np.ndarray], ts: np.ndarray, fault: dict, rng: np.random.Generator
) -> list[tuple]:
    graph, entities = build_topology(), get_entities()
    root, kind, severity = fault["root"], fault["type"], fault["severity"]
    length = fault["end"] - fault["start"]
    hops = nx.single_target_shortest_path_length(graph, root)
    logs = []
    for entity, hop in dict(hops).items():
        delay = float(rng.uniform(20, 60)) * hop
        inside = (ts >= fault["start"] + delay) & (ts < fault["end"])
        since = ts[inside] - fault["start"] - delay
        # Most faults build up in two minutes; a leak grows until it ends.
        shape = np.clip(since / 120, 0, 1)
        if kind == "memory_leak":
            shape = np.clip(since / length, 0, 1)
        level = severity * 0.7**hop * shape
        column = {m: data[m][entities.index(entity)] for m in METRICS}
        if hop == 0:
            slow = {"cpu_saturation": 2.0, "memory_leak": 1.5, "packet_loss": 1.5}
            slow |= {"dependency_latency": 4.0, "config_error": 0.0}
            fail = {"packet_loss": 8.0, "config_error": 20.0}
            if kind == "cpu_saturation":
                column["cpu"][inside] += 50 * level
            if kind == "memory_leak":
                column["mem"][inside] += 45 * level
            column["latency_p99"][inside] *= 1 + slow[kind] * level
            column["error_rate"][inside] += fail.get(kind, 0.5) * level
        else:
            column["latency_p99"][inside] *= 1 + 3 * level
            column["error_rate"][inside] += 4 * level
        column["throughput"][inside] *= 1 - 0.3 * level
        line = ROOT_LOGS.get(kind) if hop == 0 else CALLER_LOG
        if line:
            hit = rng.random(len(since)) < 0.4 * level
            logs += [(entity, int(t), *line) for t in ts[inside][hit]]
    return logs


def generate(
    days: int = 14, faults: int = 60, clean_days: int = 5, seed: int = 7
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return metric points, log events and labels."""
    rng = np.random.default_rng(seed)
    entities = get_entities()
    ts = START_TS + np.arange(days * DAY_S // STEP_S) * STEP_S
    phase = (ts % DAY_S) / DAY_S * 2 * np.pi
    shape = (len(entities), len(ts))
    # Every service has its own load level and rhythm.
    size = rng.uniform(0.6, 1.4, (len(entities), 1))
    shift = rng.uniform(-0.5, 0.5, (len(entities), 1))
    wave = np.sin(phase + shift)
    data = {
        "cpu": size * (30 + 12 * wave) + rng.normal(0, 3, shape),
        "mem": size * (40 + 6 * wave) + rng.normal(0, 2, shape),
        "latency_p99": size * (20 + 5 * wave) + rng.exponential(2, shape),
        "error_rate": 0.1 + rng.exponential(0.1, shape),
        "throughput": size * (1000 + 450 * wave) + rng.normal(0, 50, shape),
    }
    logs = []
    for entity in entities:
        for template, rate in zip(NORMAL_LOGS, (0.05, 0.04, 0.01, 0.005), strict=True):
            logs += [(entity, int(t), *template) for t in ts[rng.random(len(ts)) < rate]]

    planned = plan_faults(days, clean_days, faults, rng) if faults else []
    slot = (days - clean_days) * DAY_S / faults if faults else 0
    surges = plan_surges(START_TS + clean_days * DAY_S, slot, faults, rng) if faults else []
    for surge in surges:
        inside = (ts >= surge["start"]) & (ts < surge["end"])
        data["throughput"][:, inside] *= 1 + surge["size"]
        data["cpu"][:, inside] *= 1 + 0.6 * surge["size"]
    for fault in planned:
        logs += _apply_fault(data, ts, fault, rng)
    for name in ("cpu", "mem", "error_rate"):
        data[name] = np.clip(data[name], 0, 100)

    metrics = pd.DataFrame(
        {
            "entity": np.tile(np.repeat(entities, len(ts)), len(METRICS)),
            "metric": np.repeat(METRICS, len(ts) * len(entities)),
            "ts": np.tile(ts, len(entities) * len(METRICS)),
            "value": np.concatenate([data[m].ravel() for m in METRICS]).round(4),
        }
    ).sort_values(["ts", "entity", "metric"], ignore_index=True)
    log_frame = pd.DataFrame(logs, columns=["entity", "ts", "template_id", "level", "message"])
    log_frame = log_frame.sort_values(["ts", "entity", "template_id"], ignore_index=True)
    labels = {"start": START_TS, "clean_days": clean_days, "days": days, "faults": planned}
    labels["surges"] = surges
    return metrics, log_frame, labels
