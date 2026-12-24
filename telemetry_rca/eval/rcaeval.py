"""Root-cause scores on recorded faults: Sock Shop from RCAEval (RE2-SS, 90 cases).

Pham et al., "RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems",
https://doi.org/10.5281/zenodo.14590730, CC BY 4.0. The files are not part of this repository.

    python -m telemetry_rca.eval.rcaeval --download
    python -m telemetry_rca.eval.rcaeval --agents rule llm
"""

from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import networkx as nx
import numpy as np

from telemetry_rca.agent.evidence import Scene, changes
from telemetry_rca.eval.run import parser, run_agents, save
from telemetry_rca.store.base import LogCount, Window
from telemetry_rca.store.sqlite_store import SQLiteStore

URL = "https://zenodo.org/api/records/14590730/files/RE2-SS.zip/content"
MD5 = "bd747a8fc7c5be00c613e13fbf9dd74b"
WINDOW_S = 15  # the interval of the published log counts
BEFORE_S, AFTER_S = 600, 300
KEEP = ("simple_metrics.csv", "logts.csv", "inject_time.txt", "cluster_info.json")

# Who calls whom in Sock Shop, from its published architecture.
CALLS = [
    ("front-end", "catalogue"),
    ("front-end", "carts"),
    ("front-end", "user"),
    ("front-end", "orders"),
    ("front-end", "session-db"),
    ("orders", "carts"),
    ("orders", "user"),
    ("orders", "payment"),
    ("orders", "shipping"),
    ("orders", "orders-db"),
    ("carts", "carts-db"),
    ("catalogue", "catalogue-db"),
    ("user", "user-db"),
    ("shipping", "rabbitmq"),
    ("queue-master", "rabbitmq"),
]
METRICS = ("cpu", "mem", "diskio", "socket", "workload", "error", "latency-50", "latency-90")


def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "RE2-SS.zip"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != MD5:
        raise SystemExit(f"{archive} has MD5 {digest}, expected {MD5}")
    with zipfile.ZipFile(archive) as files:
        for name in files.namelist():
            if name.endswith(KEEP):
                files.extract(name, folder)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def load_case(folder: Path) -> tuple[SQLiteStore, int, int]:
    """Return a store with one case, its first window and the time of the injection."""
    store, services = SQLiteStore(), set(nx.DiGraph(CALLS).nodes)
    seconds = _rows(folder / "simple_metrics.csv")
    inject = int((folder / "inject_time.txt").read_text())
    # Windows are aligned so that one starts at the injection.
    shift = inject % WINDOW_S
    sums: dict[tuple[str, int], dict[str, list[float]]] = {}
    for row in seconds:
        ts = (int(row["time"]) - shift) // WINDOW_S * WINDOW_S + shift
        for column, text in row.items():
            service, _, metric = column.rpartition("_")
            if service in services and text not in ("", None):
                values = sums.setdefault((service, ts), {}).setdefault(metric, [])
                values.append(float(text))
    store.write_windows(
        [
            Window(service, ts, {m: float(np.mean(v)) for m, v in features.items()})
            for (service, ts), features in sums.items()
        ]
    )
    templates = json.loads((folder / "cluster_info.json").read_text())
    logs = []
    for row in _rows(folder / "logts.csv"):
        ts = int(row["time"])
        for column, text in row.items():
            service, _, number = column.rpartition("_")
            if service in services and text and float(text) > 0:
                message = templates[number]["template"].removeprefix(f"{service} ")
                logs.append(LogCount(service, ts, int(number), "", message, int(float(text))))
    store.write_logs(logs)
    return store, min(ts for _, ts in sums), inject


def false_alarms(scene: Scene, limit: float) -> int:
    """Services over ``limit``; before the injection every one of them is a false alarm."""
    found = (changes(scene, entity) for entity in scene.graph.nodes)
    return sum(bool(rows) and abs(rows[0].score) > limit for rows in found)


def main() -> None:
    ap = parser(__doc__)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    folder = args.data / "rcaeval"
    if args.download:
        download(folder)
        return
    graph, cases, quiet, faulty = nx.DiGraph(CALLS), [], [], []
    # The folder names hold the answer, so the order is fixed but the agent never sees a name.
    for path in sorted((folder / "RE2-SS").glob("*_*/[0-9]")):
        root, _, kind = path.parent.name.rpartition("_")
        store, _, inject = load_case(path)
        ref = inject - BEFORE_S
        scene = Scene(store, graph, METRICS, ref, inject, inject + AFTER_S, WINDOW_S)
        about = {"id": f"{path.parent.name}/{path.name}", "root": root, "type": kind}
        cases.append((about, scene))
        # The same question five minutes earlier, when nothing was wrong yet.
        early = Scene(store, graph, METRICS, ref, inject - AFTER_S, inject, WINDOW_S)
        quiet.append(early)
        faulty.append(scene)
    limits = {}
    for limit in (4.0, 6.0, 8.0, 12.0, 20.0):
        limits[str(limit)] = {
            "faults_with_an_unusual_service": sum(false_alarms(s, limit) > 0 for s in faulty),
            "quiet_periods_with_one": sum(false_alarms(s, limit) > 0 for s in quiet),
        }
    save(args.out / "detection_rcaeval.json", {"cases": len(cases), "score_limit": limits})
    print(json.dumps(limits), flush=True)
    run_agents(cases, args, "rca_rcaeval")


if __name__ == "__main__":
    main()
