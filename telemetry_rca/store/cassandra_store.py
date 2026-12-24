"""Store in Cassandra: one partition per service and day, rows in time order inside it."""

from __future__ import annotations

import json
from pathlib import Path

from cassandra.cluster import Cluster
from cassandra.concurrent import execute_concurrent_with_args

from telemetry_rca.config import settings
from telemetry_rca.store.base import LogCount, TelemetryStore, Window

DAY_S = 86_400


def create_schema(session) -> None:
    text = Path(__file__).with_name("schema.cql").read_text()
    for statement in text.split(";"):
        if statement.strip():
            session.execute(statement)


class CassandraStore(TelemetryStore):
    def __init__(self) -> None:
        self.cluster = Cluster([settings.cassandra_host], port=settings.cassandra_port)
        self.session = self.cluster.connect()
        create_schema(self.session)
        self.session.set_keyspace("telemetry")
        prepare = self.session.prepare
        self._put_window = prepare(
            "INSERT INTO windows_by_entity (entity, day, ts_start, features) VALUES (?, ?, ?, ?)"
        )
        self._put_log = prepare(
            "INSERT INTO logs_by_entity (entity, day, ts_start, template_id, level, message, count)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)"
        )
        where = "WHERE entity = ? AND day = ? AND ts_start >= ? AND ts_start < ?"
        self._get_windows = prepare(f"SELECT ts_start, features FROM windows_by_entity {where}")
        self._get_logs = prepare(
            f"SELECT ts_start, template_id, level, message, count FROM logs_by_entity {where}"
        )

    def close(self) -> None:
        self.cluster.shutdown()

    def _write(self, statement, rows: list[tuple]) -> None:
        execute_concurrent_with_args(self.session, statement, rows, concurrency=64)

    def _read(self, statement, entity: str, t0: int, t1: int) -> list:
        # A range that crosses midnight is in more than one partition.
        days = range(t0 // DAY_S, (t1 - 1) // DAY_S + 1)
        futures = [self.session.execute_async(statement, (entity, day, t0, t1)) for day in days]
        return [row for future in futures for row in future.result()]

    def write_windows(self, windows: list[Window]) -> None:
        rows = [(w.entity, w.ts // DAY_S, w.ts, w.features) for w in windows]
        self._write(self._put_window, rows)

    def write_logs(self, logs: list[LogCount]) -> None:
        rows = [
            (e.entity, e.ts // DAY_S, e.ts, e.template_id, e.level, e.message, e.count)
            for e in logs
        ]
        self._write(self._put_log, rows)

    def read_windows(self, entity: str, t0: int, t1: int) -> list[Window]:
        rows = self._read(self._get_windows, entity, t0, t1)
        return [Window(entity, r.ts_start, dict(r.features)) for r in rows]

    def read_logs(self, entity: str, t0: int, t1: int) -> list[LogCount]:
        rows = self._read(self._get_logs, entity, t0, t1)
        return [LogCount(entity, *row) for row in rows]

    def write_incident(self, incident_id: str, ts: int, report: dict) -> None:
        query = "INSERT INTO incidents (id, ts, report) VALUES (%s, %s, %s)"
        self.session.execute(query, (incident_id, ts, json.dumps(report)))

    def read_incident(self, incident_id: str) -> dict | None:
        query = "SELECT report FROM incidents WHERE id = %s"
        row = self.session.execute(query, (incident_id,)).one()
        return json.loads(row.report) if row else None


if __name__ == "__main__":  # create the tables that Spark writes to
    CassandraStore().close()
