"""Store in one SQLite file, for tests and for runs without the containers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from telemetry_rca.store.base import LogCount, TelemetryStore, Window

SCHEMA = """
CREATE TABLE IF NOT EXISTS windows (
    entity TEXT, ts INTEGER, features TEXT, PRIMARY KEY (entity, ts)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS logs (
    entity TEXT, ts INTEGER, template_id INTEGER, level TEXT, message TEXT, count INTEGER,
    PRIMARY KEY (entity, ts, template_id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS incidents (id TEXT PRIMARY KEY, ts INTEGER, report TEXT);
"""


class SQLiteStore(TelemetryStore):
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    def write_windows(self, windows: list[Window]) -> None:
        rows = [(w.entity, w.ts, json.dumps(w.features)) for w in windows]
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO windows VALUES (?, ?, ?)", rows)

    def write_logs(self, logs: list[LogCount]) -> None:
        rows = [(e.entity, e.ts, e.template_id, e.level, e.message, e.count) for e in logs]
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO logs VALUES (?, ?, ?, ?, ?, ?)", rows)

    def read_windows(self, entity: str, t0: int, t1: int) -> list[Window]:
        query = "SELECT * FROM windows WHERE entity = ? AND ts >= ? AND ts < ? ORDER BY ts"
        rows = self.db.execute(query, (entity, t0, t1))
        return [Window(name, ts, json.loads(features)) for name, ts, features in rows]

    def read_logs(self, entity: str, t0: int, t1: int) -> list[LogCount]:
        query = "SELECT * FROM logs WHERE entity = ? AND ts >= ? AND ts < ? ORDER BY ts"
        return [LogCount(*row) for row in self.db.execute(query, (entity, t0, t1))]

    def write_incident(self, incident_id: str, ts: int, report: dict) -> None:
        with self.db:
            row = (incident_id, ts, json.dumps(report))
            self.db.execute("INSERT OR REPLACE INTO incidents VALUES (?, ?, ?)", row)

    def read_incident(self, incident_id: str) -> dict | None:
        query = "SELECT report FROM incidents WHERE id = ?"
        row = self.db.execute(query, (incident_id,)).fetchone()
        return json.loads(row[0]) if row else None
