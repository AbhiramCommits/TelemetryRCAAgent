"""Detector and root-cause scores on the simulated system.

python -m telemetry_rca.eval.simulated --store sqlite|cassandra --agents rule llm
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from telemetry_rca.agent.evidence import Scene
from telemetry_rca.config import METRICS, WINDOW_S
from telemetry_rca.detect.data import load_means
from telemetry_rca.detect.detector import MODES, Detector, find_incidents, score_incidents
from telemetry_rca.eval.run import parser, run_agents, save
from telemetry_rca.ingest.windows import log_windows, metric_windows
from telemetry_rca.simulate.generator import DAY_S
from telemetry_rca.simulate.topology import build_topology, get_entities
from telemetry_rca.store.base import LogCount, TelemetryStore, Window
from telemetry_rca.store.sqlite_store import SQLiteStore

FEATURES = tuple(f"{m}_mean" for m in METRICS)
AFTER_S = 300  # the agent starts five minutes after detection


def fill_sqlite(data: Path) -> SQLiteStore:
    """The windows that Spark would write, computed in pandas (ingest/check.py compares both)."""
    store = SQLiteStore()
    windows = metric_windows(pd.read_parquet(data / "metrics.parquet"))
    names = [c for c in windows.columns if c not in ("entity", "ts")]
    store.write_windows(
        [
            Window(entity, int(ts), dict(zip(names, values, strict=True)))
            for entity, ts, *values in windows.itertuples(index=False, name=None)
        ]
    )
    logs = log_windows(pd.read_parquet(data / "logs.parquet"))
    store.write_logs([LogCount(*row) for row in logs.itertuples(index=False, name=None)])
    return store


def main() -> None:
    args = parser(__doc__).parse_args()
    labels = json.loads((args.data / "labels.json").read_text())
    if args.store == "cassandra":
        from telemetry_rca.store.cassandra_store import CassandraStore

        store: TelemetryStore = CassandraStore()
    else:
        store = fill_sqlite(args.data)

    entities, first = get_entities(), labels["start"]
    clean = labels["clean_days"] * DAY_S // WINDOW_S
    ts, values = load_means(store, entities, first, first + labels["days"] * DAY_S)
    # The last clean day sets the thresholds; the days before it teach the models.
    detector = Detector().fit(ts[:clean], values[:clean], clean - DAY_S // WINDOW_S)
    detection = {"thresholds": detector.thresholds}
    incidents = {}
    for mode in MODES:
        over = detector.over(ts, values, mode)
        incidents[mode] = find_incidents(over[clean:], ts[clean:], entities)
        detection[mode] = score_incidents(incidents[mode], labels["faults"])
        shown = {k: v for k, v in detection[mode].items() if k not in ("matches", "unmatched")}
        print(mode, json.dumps(shown), flush=True)
    save(args.out / "detection.json", detection)

    # Root causes are scored on what the seasonal baseline detected, false alarms included.
    faults = {f["id"]: f for f in labels["faults"]}
    of_incident = {n: faults[f] for f, n in detection["baseline"]["matches"].items()}
    cases = []
    for number, incident in enumerate(incidents["baseline"]):
        fault = of_incident.get(number)
        if not fault and number not in detection["baseline"]["unmatched"]:
            continue  # a second alert for a fault that already has an incident
        now = incident.detected + AFTER_S
        start = incident.start
        scene = Scene(store, build_topology(), FEATURES, start - 3600, start, now, WINDOW_S)
        about = {"id": f"incident-{number:02d}", "root": fault and fault["root"]}
        cases.append((about | {"type": fault and fault["type"]}, scene))
    run_agents(cases, args, "rca_simulated")


if __name__ == "__main__":
    main()
