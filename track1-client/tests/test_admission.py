import asyncio

import httpx
import pytest

from service.app import create_app
from service.settings import ServiceSettings


@pytest.mark.asyncio
async def test_429_overload_rejection_under_burst():
    cfg = ServiceSettings(
        max_concurrent_requests=1,
        max_queue_size=1,
        default_deadline_sec=2.0,
    )
    app = create_app(cfg)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        await client.get("/healthz")
        async with app.state.admission.admit("req-held-1", deadline_sec=2.0):
            app.state.admission._queued = 1
            res = await client.post(
                "/generate",
                headers={"X-Request-ID": "req-overload-1"},
                json={"prompt": "Burst overload check", "max_new_tokens": 8},
            )
            app.state.admission._queued = 0

        assert res.status_code == 429
        body = res.json()
        assert body["error_code"] == "OVERLOAD_REJECTED"
        assert body["request_id"] == "req-overload-1"
        assert app.state.in_flight == 0
        assert app.state.admission.in_flight == 0


@pytest.mark.asyncio
async def test_504_deadline_exceeded_when_execution_too_slow():
    cfg = ServiceSettings(
        max_concurrent_requests=2,
        max_queue_size=2,
        default_deadline_sec=0.002,
    )
    app = create_app(cfg)
    transport = httpx.ASGITransport(app=app)

    async def _slow_generate(prompt: str, max_new_tokens: int):
        await asyncio.sleep(0.05)
        return "slow", 1

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health = await client.get("/healthz")
        assert health.status_code == 200
        app.state.backend.generate = _slow_generate

        res = await client.post(
            "/generate",
            headers={"X-Request-ID": "req-timeout-1", "X-Request-Deadline-Sec": "0.002"},
            json={"prompt": "Should time out", "max_new_tokens": 8},
        )
        assert res.status_code == 504
        body = res.json()
        assert body["error_code"] == "REQUEST_DEADLINE_EXCEEDED"
        assert body["request_id"] == "req-timeout-1"
        assert app.state.in_flight == 0
        assert app.state.admission.in_flight == 0


@pytest.mark.asyncio
async def test_invalid_deadline_header_returns_400():
    cfg = ServiceSettings()
    app = create_app(cfg)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        await client.get("/healthz")
        res = await client.post(
            "/generate",
            headers={"X-Request-ID": "req-bad-deadline", "X-Request-Deadline-Sec": "-1"},
            json={"prompt": "Bad deadline", "max_new_tokens": 8},
        )
        assert res.status_code == 400
        assert res.json()["error_code"] == "INVALID_DEADLINE"
