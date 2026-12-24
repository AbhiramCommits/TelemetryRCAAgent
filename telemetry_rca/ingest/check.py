"""Compare what Spark wrote to Cassandra with the same windows computed in pandas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from telemetry_rca.ingest.windows import log_windows, metric_windows
from telemetry_rca.store.cassandra_store import CassandraStore


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/stream_check.json"))
    args = ap.parse_args()
    expected = metric_windows(pd.read_parquet(args.data / "metrics.parquet"))
    logs = log_windows(pd.read_parquet(args.data / "logs.parquet"))
    store = CassandraStore()
    t0, t1 = int(expected["ts"].min()), int(expected["ts"].max()) + 1
    names = [c for c in expected.columns if c not in ("entity", "ts")]
    report = {"windows": 0, "missing": 0, "extra": 0, "largest_relative_difference": 0.0}
    report |= {"log_rows": 0, "log_rows_different": 0}
    for entity, group in expected.groupby("entity"):
        stored = {w.ts: w.features for w in store.read_windows(entity, t0, t1)}
        wanted = set(group["ts"])
        report["windows"] += len(stored)
        report["missing"] += len(wanted - set(stored))
        report["extra"] += len(set(stored) - wanted)
        rows = group[group["ts"].isin(stored)]
        actual = np.array([[stored[t].get(n, np.nan) for n in names] for t in rows["ts"]])
        right = rows[names].to_numpy()
        gap = np.abs(actual - right) / np.maximum(np.abs(right), 1e-9)
        report["largest_relative_difference"] = max(
            report["largest_relative_difference"], float(gap.max())
        )
        columns = ["ts", "template_id", "level", "message", "count"]
        rows = logs[logs["entity"] == entity][columns].itertuples(index=False, name=None)
        found = {
            (e.ts, e.template_id, e.level, e.message, e.count)
            for e in store.read_logs(entity, t0, t1)
        }
        report["log_rows"] += len(found)
        report["log_rows_different"] += len(found ^ set(rows))
    store.close()
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    if report["missing"] or report["extra"] or report["log_rows_different"]:
        raise SystemExit("Cassandra does not hold the expected rows")


if __name__ == "__main__":
    main()
