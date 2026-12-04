from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from service.lifecycle import ServiceLifecycle, ServiceState


def test_initial_and_ready_states(tmp_path: Path) -> None:
    log_file = tmp_path / "drain.jsonl"
    lc = ServiceLifecycle(log_path=log_file)

    assert lc.state == ServiceState.STARTING
    assert lc.is_live() is True
    assert lc.is_ready() is False
    assert lc.try_accept_request() is False

    lc.mark_ready()
    assert lc.state == ServiceState.READY
    assert lc.is_live() is True
    assert lc.is_ready() is True
    assert lc.try_accept_request() is True
    assert lc.in_flight == 1
    lc.finish_request()
    assert lc.in_flight == 0


def test_drain_completes_in_flight_and_rejects_new(tmp_path: Path) -> None:
    async def _run() -> None:
        log_file = tmp_path / "drain.jsonl"
        lc = ServiceLifecycle(log_path=log_file)
        lc.mark_ready()

        assert lc.try_accept_request() is True
        assert lc.try_accept_request() is True
        assert lc.in_flight == 2

        async def finish_work() -> None:
            await asyncio.sleep(0.05)
            lc.finish_request()
            await asyncio.sleep(0.05)
            lc.finish_request()

        worker = asyncio.create_task(finish_work())
        drain_task = asyncio.create_task(lc.drain(timeout_sec=1.0))

        await asyncio.sleep(0.02)
        assert lc.state == ServiceState.DRAINING
        assert lc.is_live() is True
        assert lc.is_ready() is False
        assert lc.try_accept_request() is False

        report = await drain_task
        await worker

        assert report.initial_in_flight == 2
        assert report.completed_during_drain == 2
        assert report.expired_in_flight == 0
        assert report.reason == "drained_cleanly"
        assert report.final_state == ServiceState.STOPPED.value
        assert lc.state == ServiceState.STOPPED
        assert lc.is_live() is False

        lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
        events = [entry["event"] for entry in lines]
        assert "drain_started" in events
        assert "drain_finished" in events

    asyncio.run(_run())


def test_drain_deadline_exceeded_marks_expired(tmp_path: Path) -> None:
    async def _run() -> None:
        log_file = tmp_path / "drain.jsonl"
        lc = ServiceLifecycle(log_path=log_file)
        lc.mark_ready()

        assert lc.try_accept_request() is True
        assert lc.in_flight == 1

        report = await lc.drain(timeout_sec=0.05)

        assert report.initial_in_flight == 1
        assert report.completed_during_drain == 0
        assert report.expired_in_flight == 1
        assert report.reason == "drain_deadline_exceeded"
        assert report.final_state == ServiceState.STOPPED.value
        assert lc.state == ServiceState.STOPPED

    asyncio.run(_run())


def test_cannot_mark_ready_after_draining(tmp_path: Path) -> None:
    async def _run() -> None:
        lc = ServiceLifecycle(log_path=tmp_path / "drain.jsonl")
        lc.mark_ready()
        await lc.drain(timeout_sec=0.1)
        with pytest.raises(RuntimeError, match="Cannot transition to ready"):
            lc.mark_ready()

    asyncio.run(_run())
