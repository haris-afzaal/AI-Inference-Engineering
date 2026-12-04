import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncGenerator, Callable, Optional

logger = logging.getLogger("track1.admission")


class OverloadError(Exception):
    """Raised immediately when active + queued requests reach the configured cap."""


class DeadlineExceededError(Exception):
    """Raised when queue wait + execution exceeds the request deadline."""


@dataclass
class AdmissionStats:
    admitted: int = 0
    rejected_overload: int = 0
    timed_out: int = 0
    completed: int = 0
    peak_in_flight: int = 0
    peak_queued: int = 0


class BoundedAdmissionController:
    def __init__(
        self,
        max_concurrent: int,
        max_queue_size: int,
        default_deadline_sec: float,
        event_sink: Optional[Callable[[dict], None]] = None,
    ) -> None:
        self.max_concurrent = max_concurrent
        self.max_queue_size = max_queue_size
        self.default_deadline_sec = default_deadline_sec
        self.event_sink = event_sink

        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._in_flight = 0
        self._queued = 0
        self.stats = AdmissionStats()

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def queued(self) -> int:
        return self._queued

    @property
    def total_occupancy(self) -> int:
        return self._in_flight + self._queued

    @property
    def max_capacity(self) -> int:
        return self.max_concurrent + self.max_queue_size

    def _emit(self, payload: dict) -> None:
        logger.info(json.dumps(payload))
        if self.event_sink is not None:
            self.event_sink(payload)

    @asynccontextmanager
    async def admit(
        self,
        request_id: str,
        deadline_sec: Optional[float] = None,
    ) -> AsyncGenerator[float, None]:
        budget = deadline_sec if (deadline_sec is not None and deadline_sec > 0) else self.default_deadline_sec

        if self.total_occupancy >= self.max_capacity:
            self.stats.rejected_overload += 1
            self._emit({
                "event": "admission_rejected_overload",
                "request_id": request_id,
                "in_flight": self._in_flight,
                "queued": self._queued,
                "max_capacity": self.max_capacity,
            })
            raise OverloadError(
                f"Server overloaded: active={self._in_flight}, queued={self._queued}, cap={self.max_capacity}"
            )

        t0 = time.perf_counter()
        self._queued += 1
        self.stats.peak_queued = max(self.stats.peak_queued, self._queued)
        acquired = False

        try:
            try:
                async with asyncio.timeout(budget):
                    await self._semaphore.acquire()
                    acquired = True
            except TimeoutError as exc:
                self.stats.timed_out += 1
                self._emit({
                    "event": "admission_queue_timeout",
                    "request_id": request_id,
                    "deadline_sec": budget,
                })
                raise DeadlineExceededError(f"Request timed out waiting in queue after {budget:.3f}s") from exc
            finally:
                self._queued = max(0, self._queued - 1)

            self._in_flight += 1
            assert self._in_flight <= self.max_concurrent, "Concurrency invariant violated!"
            self.stats.admitted += 1
            self.stats.peak_in_flight = max(self.stats.peak_in_flight, self._in_flight)

            elapsed = time.perf_counter() - t0
            remaining = max(0.001, budget - elapsed)
            self._emit({
                "event": "admission_granted",
                "request_id": request_id,
                "in_flight": self._in_flight,
                "queued": self._queued,
                "remaining_deadline_sec": round(remaining, 4),
            })

            try:
                async with asyncio.timeout(remaining):
                    yield remaining
                self.stats.completed += 1
            except TimeoutError as exc:
                self.stats.timed_out += 1
                self._emit({
                    "event": "admission_execution_timeout",
                    "request_id": request_id,
                    "deadline_sec": budget,
                })
                raise DeadlineExceededError(f"Request execution exceeded deadline of {budget:.3f}s") from exc
        finally:
            if acquired:
                self._in_flight = max(0, self._in_flight - 1)
                self._semaphore.release()
                self._emit({
                    "event": "admission_released",
                    "request_id": request_id,
                    "in_flight": self._in_flight,
                    "queued": self._queued,
                })
