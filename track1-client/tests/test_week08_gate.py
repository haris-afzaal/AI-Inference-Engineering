from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path

import httpx
import pytest
import uvicorn

from service.app import create_app
from service.lifecycle import ServiceState
from service.logging import RequestLifecycleLogger
from service.settings import ServiceSettings


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.asyncio
async def test_week08_nine_scenario_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    gate_log = Path("artifacts/day56/week08-gate-run.jsonl")
    gate_log.parent.mkdir(parents=True, exist_ok=True)
    if gate_log.exists():
        gate_log.unlink()

    monkeypatch.setenv("INFERENCE_REQUEST_LOG_PATH", str(gate_log))
    monkeypatch.setenv("INFERENCE_DRAIN_TIMEOUT_SEC", "2.0")

    settings = ServiceSettings(
        model_id="fake-llm-v1",
        startup_delay_sec=0.15,
        max_concurrent_requests=1,
        max_queue_size=1,
        default_deadline_sec=2.0,
    )
    app = create_app(settings)
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve())

    try:
        async with httpx.AsyncClient(base_url=base_url) as client:
            for _ in range(50):
                try:
                    hz = await client.get("/healthz")
                    if hz.status_code == 200:
                        break
                except httpx.ConnectError:
                    await asyncio.sleep(0.01)

            # 1. Readiness transition (starting -> 503 on /readyz, then 200 when ready)
            rz_init = await client.get("/readyz")
            if rz_init.status_code == 503:
                assert rz_init.json()["error_code"] == "MODEL_NOT_READY"

            for _ in range(50):
                rz = await client.get("/readyz")
                if rz.status_code == 200:
                    break
                await asyncio.sleep(0.02)
            assert rz.status_code == 200
            assert rz.json()["state"] == "ready"

            # 2. Valid request
            valid_resp = await client.post(
                "/generate",
                headers={"X-Request-ID": "req-gate-01-valid"},
                json={"prompt": "week 8 valid request", "max_new_tokens": 16},
            )
            assert valid_resp.status_code == 200
            assert valid_resp.headers["X-Request-ID"] == "req-gate-01-valid"

            # 3. Malformed request (empty prompt -> 422)
            bad_resp = await client.post(
                "/generate",
                headers={"X-Request-ID": "req-gate-02-malformed"},
                json={"prompt": "", "max_new_tokens": 16},
            )
            assert bad_resp.status_code == 422
            assert bad_resp.json()["error_code"] == "VALIDATION_ERROR"

            # 4. Slow backend (multi-chunk delay within generous deadline)
            slow_backend_chunks = []
            async with client.stream(
                "POST",
                "/generate",
                headers={"X-Request-ID": "req-gate-03-slow-backend", "X-Request-Deadline-Sec": "2.0"},
                json={"prompt": "slow backend stream", "stream": True, "num_chunks": 3, "chunk_delay_sec": 0.08},
            ) as sb_resp:
                assert sb_resp.status_code == 200
                async for line in sb_resp.aiter_lines():
                    if line:
                        slow_backend_chunks.append(json.loads(line))
            assert len(slow_backend_chunks) == 3
            assert slow_backend_chunks[-1]["done"] is True

            # 5. Slow client (consumer pauses between chunk reads without losing chunks or leaking tasks)
            slow_client_chunks = []
            async with client.stream(
                "POST",
                "/generate",
                headers={"X-Request-ID": "req-gate-04-slow-client"},
                json={"prompt": "slow client reader", "stream": True, "num_chunks": 4, "chunk_delay_sec": 0.01},
            ) as sc_resp:
                assert sc_resp.status_code == 200
                async for line in sc_resp.aiter_lines():
                    if line:
                        slow_client_chunks.append(json.loads(line))
                        await asyncio.sleep(0.06)
            assert [c["chunk_index"] for c in slow_client_chunks] == [1, 2, 3, 4]
            assert len(app.state.streaming_backend.active_tasks) == 0
            assert app.state.lifecycle.in_flight == 0

            # 6 & 7. Timeout (504) and Full-Queue Overload (429)
            async def _hold_slot() -> None:
                async with client.stream(
                    "POST",
                    "/generate",
                    headers={"X-Request-ID": "req-gate-holder"},
                    json={"prompt": "hold concurrency", "stream": True, "num_chunks": 5, "chunk_delay_sec": 0.05},
                ) as resp:
                    async for _ in resp.aiter_lines():
                        pass

            holder_task = asyncio.create_task(_hold_slot())
            await asyncio.sleep(0.04)

            timeout_task = asyncio.create_task(
                client.post(
                    "/generate",
                    headers={"X-Request-ID": "req-gate-05-timeout", "X-Request-Deadline-Sec": "0.03"},
                    json={"prompt": "queued past deadline", "max_new_tokens": 8},
                )
            )
            await asyncio.sleep(0.01)

            overload_resp = await client.post(
                "/generate",
                headers={"X-Request-ID": "req-gate-06-overload"},
                json={"prompt": "overflow bounded queue", "max_new_tokens": 8},
            )
            assert overload_resp.status_code == 429
            assert overload_resp.json()["error_code"] == "OVERLOAD_REJECTED"

            timeout_resp = await timeout_task
            assert timeout_resp.status_code == 504
            assert timeout_resp.json()["error_code"] == "REQUEST_DEADLINE_EXCEEDED"
            await holder_task

            # 8. Client cancellation mid-stream
            cancelled_chunks = []
            async with client.stream(
                "POST",
                "/generate",
                headers={"X-Request-ID": "req-gate-07-cancel"},
                json={"prompt": "cancel after 2 chunks", "stream": True, "num_chunks": 5, "chunk_delay_sec": 0.05},
            ) as cancel_resp:
                assert cancel_resp.status_code == 200
                async for line in cancel_resp.aiter_lines():
                    if line:
                        cancelled_chunks.append(json.loads(line))
                        if len(cancelled_chunks) == 2:
                            break
            await asyncio.sleep(0.08)
            assert len(cancelled_chunks) == 2
            assert len(app.state.streaming_backend.active_tasks) == 0
            assert app.state.lifecycle.in_flight == 0

            # 9. Graceful drain (503 for new work, in-flight finishes cleanly -> stopped)
            drain_holder = asyncio.create_task(
                client.post(
                    "/generate",
                    headers={"X-Request-ID": "req-gate-08-drain-inflight"},
                    json={"prompt": "finish during drain", "stream": True, "num_chunks": 4, "chunk_delay_sec": 0.05},
                )
            )
            await asyncio.sleep(0.04)
            assert app.state.lifecycle.in_flight == 1

            drain_task = asyncio.create_task(app.state.lifecycle.drain(timeout_sec=2.0))
            await asyncio.sleep(0.02)
            assert app.state.lifecycle.state == ServiceState.DRAINING

            rz_draining = await client.get("/readyz")
            assert rz_draining.status_code == 503
            assert rz_draining.json()["error_code"] == "SERVICE_DRAINING"

            drain_reject = await client.post(
                "/generate",
                headers={"X-Request-ID": "req-gate-09-drain-reject"},
                json={"prompt": "new work during drain"},
            )
            assert drain_reject.status_code == 503
            assert drain_reject.json()["error_code"] == "SERVICE_DRAINING"

            inflight_resp = await drain_holder
            assert inflight_resp.status_code == 200
            report = await drain_task
            assert report.completed_during_drain == 1
            assert report.expired_in_flight == 0
            assert report.reason == "drained_cleanly"
            assert app.state.lifecycle.state == ServiceState.STOPPED

        # Verify JSONL correlation across scenarios
        req_logger = RequestLifecycleLogger(log_path=gate_log)
        assert [e["state"] for e in req_logger.read_request_trace("req-gate-01-valid")] == [
            "accepted",
            "started",
            "completed",
        ]
        sb_trace = req_logger.read_request_trace("req-gate-03-slow-backend")
        assert [e["state"] for e in sb_trace] == ["accepted", "started", "first_chunk", "completed"]
        assert sb_trace[-1]["duration_ms"] >= 200.0
        assert req_logger.read_request_trace("req-gate-05-timeout")[-1]["error_code"] == "REQUEST_DEADLINE_EXCEEDED"
        assert req_logger.read_request_trace("req-gate-06-overload")[-1]["error_code"] == "OVERLOAD_REJECTED"
    finally:
        server.should_exit = True
        await server_task
