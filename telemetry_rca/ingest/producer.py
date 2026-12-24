"""Replay a recorded dataset into Kafka as fast as the broker takes it."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic

from telemetry_rca.config import settings

TOPICS = {"metrics": "telemetry.metrics", "logs": "telemetry.logs"}


def create_topics(partitions: int = 4) -> None:
    admin = AdminClient({"bootstrap.servers": settings.kafka})
    existing = admin.list_topics(timeout=30).topics
    new = [NewTopic(t, partitions, 1) for t in TOPICS.values() if t not in existing]
    for future in admin.create_topics(new).values() if new else ():
        future.result()


def send(frame: pd.DataFrame, topic: str) -> dict[str, float]:
    failed = []
    producer = Producer(
        {
            "bootstrap.servers": settings.kafka,
            "enable.idempotence": True,
            "linger.ms": 20,
            "compression.type": "lz4",
        }
    )

    def on_delivery(error, _message) -> None:
        if error is not None:
            failed.append(str(error))

    started = time.perf_counter()
    columns = list(frame.columns)
    for row in frame.itertuples(index=False, name=None):
        value = json.dumps(dict(zip(columns, row, strict=True))).encode()
        while True:
            try:
                producer.produce(topic, value, key=row[0].encode(), on_delivery=on_delivery)
                break
            except BufferError:  # the local queue is full: let it drain
                producer.poll(0.1)
        producer.poll(0)
    producer.flush()
    if failed:
        raise RuntimeError(f"{len(failed)} messages were not delivered, first error: {failed[0]}")
    seconds = time.perf_counter() - started
    return {"messages": len(frame), "seconds": seconds, "per_second": len(frame) / seconds}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/producer.json"))
    args = ap.parse_args()
    create_topics()
    report = {
        name: send(pd.read_parquet(args.data / f"{name}.parquet"), topic)
        for name, topic in TOPICS.items()
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
