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
async def test_end_to_end_production_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    artifact_log = Path("artifacts/day55-lifecycle-run.jsonl")
    artifact_log.parent.mkdir(parents=True, exist_ok=True)
    if artifact_log.exists():
        artifact_log.unlink()

    monkeypatch.setenv("INFERENCE_REQUEST_LOG_PATH", str(artifact_log))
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
        # Wait until socket accepts connections (during startup_delay_sec)
        async with httpx.AsyncClient(base_url=base_url) as client:
            for _ in range(50):
                try:
                    hz = await client.get("/healthz")
                    if hz.status_code == 200:
                        break
                except httpx.ConnectError:
                    await asyncio.sleep(0.01)

            # 1. Readiness transition: starting -> 503 on /readyz, 200 on /healthz
            rz_starting = await client.get("/readyz")
            if rz_starting.status_code == 503:
                assert rz_starting.json()["error_code"] == "MODEL_NOT_READY"

            # Wait for transition to READY
            for _ in range(50):
                rz = await client.get("/readyz")
                if rz.status_code == 200:
                    break
                await asyncio.sleep(0.02)
            assert rz.status_code == 200
            assert rz.json()["state"] == "ready"

            # 2. Valid non-streaming request
            ok_resp = await client.post(
                "/generate",
                headers={"X-Request-ID": "req-int-valid"},
                json={"prompt": "integration valid check", "max_new_tokens": 16},
            )
            assert ok_resp.status_code == 200
            assert ok_resp.headers["X-Request-ID"] == "req-int-valid"

            # 3. Malformed request (empty prompt -> 422)
            bad_resp = await client.post(
                "/generate",
                headers={"X-Request-ID": "req-int-malformed"},
                json={"prompt": "", "max_new_tokens": 16},
            )
            assert bad_resp.status_code == 422
            assert bad_resp.json()["error_code"] == "VALIDATION_ERROR"

            # 4. Streaming client cancellation after 2 chunks
            received_chunks = []
            async with client.stream(
                "POST",
                "/generate",
                headers={"X-Request-ID": "req-int-cancel"},
                json={"prompt": "cancel mid stream", "stream": True, "num_chunks": 5, "chunk_delay_sec": 0.05},
            ) as stream_resp:
                assert stream_resp.status_code == 200
                async for line in stream_resp.aiter_lines():
                    if line:
                        received_chunks.append(json.loads(line))
                        if len(received_chunks) == 2:
                            break
            await asyncio.sleep(0.08)
            assert len(received_chunks) == 2
            assert len(app.state.streaming_backend.active_tasks) == 0
            assert app.state.lifecycle.in_flight == 0

            # 5 & 6. Full-queue overload (429) and request deadline timeout (504)
            # Hold concurrency slot (1) with a 0.25s stream
            async def _hold_slot() -> None:
                async with client.stream(
                    "POST",
                    "/generate",
                    headers={"X-Request-ID": "req-int-holder"},
                    json={"prompt": "hold concurrency", "stream": True, "num_chunks": 5, "chunk_delay_sec": 0.05},
                ) as resp:
                    async for _ in resp.aiter_lines():
                        pass

            holder_task = asyncio.create_task(_hold_slot())
            await asyncio.sleep(0.04)

            # Occupy the single queue slot (max_queue_size=1) with a tight deadline -> 504
            timeout_task = asyncio.create_task(
                client.post(
                    "/generate",
                    headers={"X-Request-ID": "req-int-timeout", "X-Request-Deadline-Sec": "0.03"},
                    json={"prompt": "queued past deadline", "max_new_tokens": 8},
                )
            )
            await asyncio.sleep(0.01)

            # Third concurrent request exceeds concurrency (1) + queue (1) -> 429
            overload_resp = await client.post(
                "/generate",
                headers={"X-Request-ID": "req-int-overload"},
                json={"prompt": "overflow queue", "max_new_tokens": 8},
            )
            assert overload_resp.status_code == 429
            assert overload_resp.json()["error_code"] == "OVERLOAD_REJECTED"

            timeout_resp = await timeout_task
            assert timeout_resp.status_code == 504
            assert timeout_resp.json()["error_code"] == "REQUEST_DEADLINE_EXCEEDED"
            await holder_task

            # 7. Graceful drain while an accepted request is in-flight
            drain_holder = asyncio.create_task(
                client.post(
                    "/generate",
                    headers={"X-Request-ID": "req-int-inflight-drain"},
                    json={"prompt": "finish during drain", "stream": True, "num_chunks": 4, "chunk_delay_sec": 0.05},
                )
            )
            await asyncio.sleep(0.04)
            assert app.state.lifecycle.in_flight == 1

            drain_task = asyncio.create_task(app.state.lifecycle.drain(timeout_sec=2.0))
            await asyncio.sleep(0.02)
            assert app.state.lifecycle.state == ServiceState.DRAINING

            # /readyz and new /generate must return 503 during drain
            rz_draining = await client.get("/readyz")
            assert rz_draining.status_code == 503
            assert rz_draining.json()["error_code"] == "SERVICE_DRAINING"

            rejected_during_drain = await client.post(
                "/generate",
                headers={"X-Request-ID": "req-int-drain-reject"},
                json={"prompt": "rejected while draining"},
            )
            assert rejected_during_drain.status_code == 503
            assert rejected_during_drain.json()["error_code"] == "SERVICE_DRAINING"

            # In-flight request finishes cleanly and drain exits with 0 expired
            inflight_resp = await drain_holder
            assert inflight_resp.status_code == 200
            report = await drain_task
            assert report.completed_during_drain == 1
            assert report.expired_in_flight == 0
            assert report.reason == "drained_cleanly"
            assert app.state.lifecycle.state == ServiceState.STOPPED

        # Verify correlated JSONL log artifact
        req_logger = RequestLifecycleLogger(log_path=artifact_log)
        valid_trace = [e["state"] for e in req_logger.read_request_trace("req-int-valid")]
        assert valid_trace == ["accepted", "started", "completed"]

        overload_trace = req_logger.read_request_trace("req-int-overload")
        assert overload_trace[-1]["state"] == "rejected"
        assert overload_trace[-1]["error_code"] == "OVERLOAD_REJECTED"

        timeout_trace = req_logger.read_request_trace("req-int-timeout")
        assert timeout_trace[-1]["state"] == "timed_out"
        assert timeout_trace[-1]["error_code"] == "REQUEST_DEADLINE_EXCEEDED"
    finally:
        server.should_exit = True
        await server_task
