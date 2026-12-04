from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class ServiceState(str, Enum):
    STARTING = "starting"
    READY = "ready"
    DRAINING = "draining"
    STOPPED = "stopped"


@dataclass(frozen=True)
class DrainReport:
    initial_in_flight: int
    completed_during_drain: int
    expired_in_flight: int
    elapsed_sec: float
    drain_timeout_sec: float
    reason: str
    final_state: str


class ServiceLifecycle:
    """Tracks service states (starting -> ready -> draining -> stopped) and graceful drain."""

    def __init__(self, log_path: str | Path | None = "logs/day53-drain.jsonl") -> None:
        self._state: ServiceState = ServiceState.STARTING
        self._in_flight: int = 0
        self._completed_during_drain: int = 0
        self._drained_event = asyncio.Event()
        self._drained_event.set()
        self._log_path = Path(log_path) if log_path is not None else None
        self._last_report: DrainReport | None = None
        self._emit("state_init", state=self._state.value)

    @property
    def state(self) -> ServiceState:
        return self._state

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def last_report(self) -> DrainReport | None:
        return self._last_report

    def is_live(self) -> bool:
        return self._state != ServiceState.STOPPED

    def is_ready(self) -> bool:
        return self._state == ServiceState.READY

    def mark_ready(self) -> None:
        if self._state != ServiceState.STARTING:
            raise RuntimeError(f"Cannot transition to ready from {self._state.value}")
        self._state = ServiceState.READY
        self._emit("state_transition", to_state=self._state.value)

    def try_accept_request(self) -> bool:
        if self._state != ServiceState.READY:
            return False
        self._in_flight += 1
        self._drained_event.clear()
        return True

    def finish_request(self) -> None:
        if self._in_flight <= 0:
            return
        self._in_flight -= 1
        if self._state == ServiceState.DRAINING:
            self._completed_during_drain += 1
        if self._in_flight == 0:
            self._drained_event.set()

    async def drain(self, timeout_sec: float) -> DrainReport:
        if self._state == ServiceState.STOPPED and self._last_report is not None:
            return self._last_report

        start = time.monotonic()
        initial_in_flight = self._in_flight
        self._completed_during_drain = 0
        self._state = ServiceState.DRAINING
        self._emit(
            "drain_started",
            state=self._state.value,
            initial_in_flight=initial_in_flight,
            drain_timeout_sec=timeout_sec,
        )

        reason = "drained_cleanly"
        if self._in_flight > 0:
            try:
                await asyncio.wait_for(self._drained_event.wait(), timeout=timeout_sec)
            except asyncio.TimeoutError:
                reason = "drain_deadline_exceeded"

        elapsed = round(time.monotonic() - start, 4)
        expired = self._in_flight
        self._state = ServiceState.STOPPED

        report = DrainReport(
            initial_in_flight=initial_in_flight,
            completed_during_drain=self._completed_during_drain,
            expired_in_flight=expired,
            elapsed_sec=elapsed,
            drain_timeout_sec=timeout_sec,
            reason=reason,
            final_state=self._state.value,
        )
        self._last_report = report
        self._emit("drain_finished", **asdict(report))
        return report

    def _emit(self, event: str, **fields: Any) -> None:
        if self._log_path is None:
            return
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": round(time.time(), 4), "event": event, **fields}
        with self._log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
