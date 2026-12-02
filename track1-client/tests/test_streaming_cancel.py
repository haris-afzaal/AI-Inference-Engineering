import asyncio
import json
from pathlib import Path

import httpx
import pytest
import pytest_asyncio

from service.app import create_app
from service.settings import ServiceSettings


def _build_test_app(recorded_events: list[dict]):
    settings = ServiceSettings(
        app_name="test-inference-stream",
        model_id="stub-llama-8b",
        startup_delay_sec=0.0,
        force_unready=False,
    )
    app = create_app(settings=settings)
    return app


@pytest_asyncio.fixture
async def app_with_events():
    events: list[dict] = []
    app = _build_test_app(events)
    async with app.router.lifespan_context(app):
        app.state.streaming_backend.event_sink = events.append
        yield app, events


@pytest.mark.asyncio
async def test_normal_stream_five_chunks(app_with_events):
    app, events = app_with_events
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        chunks = []
        async with client.stream(
            "POST",
            "/generate",
            headers={"X-Request-ID": "req-normal-01"},
            json={"prompt": "Explain KV cache", "stream": True, "num_chunks": 5, "chunk_delay_sec": 0.01},
        ) as resp:
            assert resp.status_code == 200
            async for line in resp.aiter_lines():
                if line:
                    chunks.append(json.loads(line))

    assert len(chunks) == 5
    assert [c["chunk_index"] for c in chunks] == [1, 2, 3, 4, 5]
    assert chunks[-1]["done"] is True
    assert len(app.state.streaming_backend.active_tasks) == 0
    assert app.state.in_flight == 0


@pytest.mark.asyncio
async def test_client_cancellation_after_two_chunks(app_with_events):
    app, events = app_with_events
    transport = httpx.ASGITransport(app=app)
    received = []

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        async with client.stream(
            "POST",
            "/generate",
            headers={"X-Request-ID": "req-cancel-02"},
            json={"prompt": "Cancel me early", "stream": True, "num_chunks": 5, "chunk_delay_sec": 0.03},
        ) as resp:
            assert resp.status_code == 200
            async for line in resp.aiter_lines():
                if line:
                    received.append(json.loads(line))
                    if len(received) == 2:
                        break  # Client closes stream after 2 chunks

    await asyncio.sleep(0.05)

    assert len(received) == 2
    assert len(app.state.streaming_backend.active_tasks) == 0
    assert app.state.in_flight == 0

    req_events = [e["event"] for e in events if e.get("request_id") == "req-cancel-02"]
    assert "backend_task_cancelled" in req_events
    assert "stream_terminated" in req_events


@pytest.mark.asyncio
async def test_backend_exception_mid_stream(app_with_events):
    app, events = app_with_events
    transport = httpx.ASGITransport(app=app)
    received = []

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        async with client.stream(
            "POST",
            "/generate",
            headers={"X-Request-ID": "req-err-03"},
            json={
                "prompt": "Trigger backend error",
                "stream": True,
                "num_chunks": 5,
                "chunk_delay_sec": 0.01,
                "fail_on_chunk": 3,
            },
        ) as resp:
            assert resp.status_code == 200
            async for line in resp.aiter_lines():
                if line:
                    received.append(json.loads(line))

    assert len(received) == 3
    assert received[-1]["error_code"] == "BACKEND_STREAM_ERROR"
    assert received[-1]["done"] is True
    assert len(app.state.streaming_backend.active_tasks) == 0
    assert app.state.in_flight == 0


@pytest.mark.asyncio
async def test_slow_client_disconnect_and_export_logs(app_with_events):
    app, events = app_with_events
    transport = httpx.ASGITransport(app=app)
    received = []

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        async with client.stream(
            "POST",
            "/generate",
            headers={"X-Request-ID": "req-slow-04"},
            json={"prompt": "Slow consumer drop", "stream": True, "num_chunks": 5, "chunk_delay_sec": 0.02},
        ) as resp:
            async for line in resp.aiter_lines():
                if line:
                    await asyncio.sleep(0.04)  # Simulate slow consumer
                    received.append(json.loads(line))
                    if len(received) == 1:
                        break

    await asyncio.sleep(0.05)
    assert len(app.state.streaming_backend.active_tasks) == 0
    assert app.state.in_flight == 0

    log_path = Path("logs/day51-cancel.jsonl")
    with log_path.open("a", encoding="utf-8") as fh:
        for ev in events:
            fh.write(json.dumps(ev) + "\n")
    assert log_path.exists()
