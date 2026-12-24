"""Write speed and range-read latency of a store.

python -m telemetry_rca.eval.store_bench --store cassandra
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from telemetry_rca.eval.run import parser, save
from telemetry_rca.ingest.windows import metric_windows
from telemetry_rca.store.base import TelemetryStore, Window
from telemetry_rca.store.sqlite_store import SQLiteStore


def read_times(store: TelemetryStore, entities: list[str], start: int, end: int, span: int) -> dict:
    rng = np.random.default_rng(0)
    millis = []
    for _ in range(500):
        t0 = int(rng.integers(start, end - span))
        began = time.perf_counter()
        rows = store.read_windows(str(rng.choice(entities)), t0, t0 + span)
        millis.append((time.perf_counter() - began) * 1000)
        if abs(len(rows) - span // 60) > 1:
            raise SystemExit(f"read {len(rows)} windows, expected {span // 60}")
    p50, p95 = np.percentile(millis, [50, 95])
    return {"p50_ms": float(p50), "p95_ms": float(p95)}


def main() -> None:
    args = parser(__doc__).parse_args()
    frame = metric_windows(pd.read_parquet(args.data / "metrics.parquet"))
    names = [c for c in frame.columns if c not in ("entity", "ts")]
    windows = [
        Window(entity, int(ts), dict(zip(names, values, strict=True)))
        for entity, ts, *values in frame.itertuples(index=False, name=None)
    ]
    if args.store == "cassandra":
        from telemetry_rca.store.cassandra_store import CassandraStore

        store: TelemetryStore = CassandraStore()
    else:
        path = args.out / "bench.db"
        path.unlink(missing_ok=True)
        store = SQLiteStore(path)
    began = time.perf_counter()
    store.write_windows(windows)
    seconds = time.perf_counter() - began
    entities, start, end = sorted(set(frame["entity"])), frame["ts"].min(), frame["ts"].max()
    report = {
        "windows": len(windows),
        "windows_written_per_second": len(windows) / seconds,
        "read_1_hour": read_times(store, entities, start, end, 3600),
        "read_24_hours": read_times(store, entities, start, end, 86_400),
    }
    save(args.out / f"store_{args.store}.json", report)
    print(report)


if __name__ == "__main__":
    main()
