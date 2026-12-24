"""What the detector and the agent need from a telemetry store."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Window:
    entity: str
    ts: int
    features: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class LogCount:
    entity: str
    ts: int
    template_id: int
    level: str
    message: str
    count: int


class TelemetryStore(ABC):
    """Ranges include ``t0`` and exclude ``t1``; rows come back in time order."""

    @abstractmethod
    def write_windows(self, windows: list[Window]) -> None: ...

    @abstractmethod
    def write_logs(self, logs: list[LogCount]) -> None: ...

    @abstractmethod
    def read_windows(self, entity: str, t0: int, t1: int) -> list[Window]: ...

    @abstractmethod
    def read_logs(self, entity: str, t0: int, t1: int) -> list[LogCount]: ...

    @abstractmethod
    def write_incident(self, incident_id: str, ts: int, report: dict) -> None: ...

    @abstractmethod
    def read_incident(self, incident_id: str) -> dict | None: ...
