from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families

from service.app import create_app
from service.metrics import ServiceMetrics
from service.settings import validate_settings_or_raise


def _make_settings(**overrides):
    base = validate_settings_or_raise()
    if dataclasses.is_dataclass(base):
        return dataclasses.replace(base, **overrides)
    return base.model_copy(update=overrides)


def _parse_metrics(text: str) -> dict[str, dict[tuple[tuple[str, str], ...], float]]:
    parsed: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
    for family in text_string_to_metric_families(text):
        samples = parsed.setdefault(family.name, {})
        for sample in family.samples:
            if sample.name == family.name or sample.name == f"{family.name}_total":
                key = tuple(sorted(sample.labels.items()))
                samples[key] = sample.value
    return parsed


@pytest.mark.asyncio
async def test_metrics_endpoint_and_lifecycle_scenarios(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    log_path = tmp_path / "day58-requests.jsonl"
    monkeypatch.setenv("INFERENCE_REQUEST_LOG_PATH", str(log_path))

    cfg = _make_settings(
        model_id="test-metrics-model",
        max_concurrent_requests=1,
        max_queue_size=0,
        default_deadline_sec=0.5,
    )
    app = create_app(cfg)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Success (non-streaming)
            ok_resp = await client.post(
                "/generate",
                headers={"X-Request-ID": "req-ok-01"},
                json={"prompt": "hello metrics world", "max_new_tokens": 8},
            )
            assert ok_resp.status_code == 200

            # 2. Validation failure (422)
            bad_resp = await client.post(
                "/generate",
                headers={"X-Request-ID": "req-val-02"},
                json={"prompt": "", "max_new_tokens": 8},
            )
            assert bad_resp.status_code == 422

            # 3. Deadline timeout (504)
            async def _slow_generate(prompt: str, max_new_tokens: int):
                await asyncio.sleep(0.15)
                return "late", 1

            monkeypatch.setattr(app.state.backend, "generate", _slow_generate)
            to_resp = await client.post(
                "/generate",
                headers={"X-Request-ID": "req-to-03", "X-Request-Deadline-Sec": "0.02"},
                json={"prompt": "slow request", "max_new_tokens": 4},
            )
            assert to_resp.status_code == 504

            # 4. Streaming client cancellation
            async with client.stream(
                "POST",
                "/generate",
                headers={"X-Request-ID": "req-cancel-04"},
                json={"prompt": "stream cancel test", "stream": True, "num_chunks": 8, "chunk_delay_sec": 0.03},
            ) as stream_resp:
                assert stream_resp.status_code == 200
                first_line = await stream_resp.aiter_lines().__anext__()
                assert first_line
            await asyncio.sleep(0.03)

            # 5. Admission rejection (429 OVERLOAD_REJECTED) while single slot is held
            gate = asyncio.Event()

            async def _blocking_generate(prompt: str, max_new_tokens: int):
                await gate.wait()
                return "unblocked", 2

            monkeypatch.setattr(app.state.backend, "generate", _blocking_generate)
            inflight_task = asyncio.create_task(
                client.post(
                    "/generate",
                    headers={"X-Request-ID": "req-hold-05"},
                    json={"prompt": "hold slot", "max_new_tokens": 4},
                )
            )
            await asyncio.sleep(0.02)

            # While req-hold-05 is executing, active in_flight gauge must be 1
            mid_metrics = _parse_metrics((await client.get("/metrics")).text)
            assert mid_metrics["inference_active_requests"][(("model", "test-metrics-model"), ("stage", "in_flight"))] == 1.0

            rej_resp = await client.post(
                "/generate",
                headers={"X-Request-ID": "req-rej-06"},
                json={"prompt": "rejected overload", "max_new_tokens": 4},
            )
            assert rej_resp.status_code == 429

            gate.set()
            assert (await inflight_task).status_code == 200

            # Scrape final Prometheus exposition text
            scrape = await client.get("/metrics")
            assert scrape.status_code == 200
            assert "text/plain" in scrape.headers["content-type"]
            body = scrape.text

            # Verify no high-cardinality request_id or prompt leaked into /metrics
            assert "req-ok-01" not in body
            assert "hello metrics world" not in body

            metrics = _parse_metrics(body)
            reqs = metrics["inference_requests"]
            errs = metrics["inference_errors"]
            active = metrics["inference_active_requests"]

            assert reqs[(("endpoint", "/generate"), ("model", "test-metrics-model"), ("outcome", "completed"))] == 2.0
            assert reqs[(("endpoint", "/generate"), ("model", "test-metrics-model"), ("outcome", "rejected"))] == 2.0
            assert reqs[(("endpoint", "/generate"), ("model", "test-metrics-model"), ("outcome", "timed_out"))] == 1.0
            assert reqs[(("endpoint", "/generate"), ("model", "test-metrics-model"), ("outcome", "cancelled"))] == 1.0

            assert errs[(("error_code", "VALIDATION_ERROR"), ("model", "test-metrics-model"))] == 1.0
            assert errs[(("error_code", "REQUEST_DEADLINE_EXCEEDED"), ("model", "test-metrics-model"))] == 1.0
            assert errs[(("error_code", "OVERLOAD_REJECTED"), ("model", "test-metrics-model"))] == 1.0

            # Gauge must return cleanly to 0 after all completions, errors, timeouts, and cancellations
            assert active[(("model", "test-metrics-model"), ("stage", "in_flight"))] == 0.0

    # Minor task check: verify bounded request_id correlates failed request in JSONL log
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    timeout_events = [r for r in lines if r.get("request_id") == "req-to-03"]
    assert any(r.get("error_code") == "REQUEST_DEADLINE_EXCEEDED" for r in timeout_events)


def test_metrics_rejects_unbounded_labels():
    m = ServiceMetrics(model_id="test-metrics-model")
    with pytest.raises(ValueError, match="CARDINALITY_VIOLATION"):
        m.record_error("req-123456")
    with pytest.raises(ValueError, match="CARDINALITY_VIOLATION"):
        m.record_request("/generate", "req-123456")
