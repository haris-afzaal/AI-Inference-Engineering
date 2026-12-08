from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from service.app import create_app
from service.logging import RequestLifecycleLogger, RequestState
from service.settings import ServiceSettings


def test_request_trace_correlation_and_terminal_fields(tmp_path: Path) -> None:
    log_file = tmp_path / "requests.jsonl"
    req_log = RequestLifecycleLogger(log_path=log_file)

    req_log.log_transition("req-101", RequestState.ACCEPTED, model_id="fake-llm-v1", prompt_chars=24)
    req_log.log_transition("req-102", RequestState.ACCEPTED, model_id="fake-llm-v1", prompt_chars=10)
    req_log.log_transition("req-101", RequestState.QUEUED, extra={"queue_depth": 1})
    req_log.log_transition("req-101", RequestState.STARTED, model_id="fake-llm-v1")
    req_log.log_transition("req-101", RequestState.FIRST_CHUNK, duration_ms=42.5)
    req_log.log_transition(
        "req-101",
        RequestState.COMPLETED,
        model_id="fake-llm-v1",
        tokens_generated=12,
        duration_ms=115.2,
        reason="ok",
    )

    trace = req_log.read_request_trace("req-101")
    assert [e["state"] for e in trace] == ["accepted", "queued", "started", "first_chunk", "completed"]
    assert trace[-1]["reason"] == "ok"
    assert trace[-1]["duration_ms"] == 115.2
    assert trace[-1]["tokens_generated"] == 12


def test_terminal_state_requires_reason_and_duration(tmp_path: Path) -> None:
    req_log = RequestLifecycleLogger(log_path=tmp_path / "requests.jsonl")

    with pytest.raises(ValueError, match="requires a non-empty reason"):
        req_log.log_transition("req-bad-1", RequestState.TIMED_OUT, duration_ms=50.0)

    with pytest.raises(ValueError, match="requires a non-negative duration_ms"):
        req_log.log_transition("req-bad-2", RequestState.REJECTED, reason="overload")


def test_forbidden_raw_prompt_fields_rejected(tmp_path: Path) -> None:
    req_log = RequestLifecycleLogger(log_path=tmp_path / "requests.jsonl")

    with pytest.raises(ValueError, match="Forbidden high-cardinality/PII fields"):
        req_log.log_transition(
            "req-pii",
            RequestState.ACCEPTED,
            extra={"raw_prompt": "secret user text"},
        )


def test_fastapi_generate_writes_correlated_request_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_file = tmp_path / "day54-api.jsonl"
    monkeypatch.setenv("INFERENCE_REQUEST_LOG_PATH", str(log_file))

    app = create_app(ServiceSettings(model_id="fake-llm-v1"))
    with TestClient(app) as client:
        resp = client.post(
            "/generate",
            headers={"X-Request-ID": "req-e2e-54"},
            json={"prompt": "trace this request", "max_new_tokens": 16},
        )
        assert resp.status_code == 200
        assert resp.headers["X-Request-ID"] == "req-e2e-54"

    trace = RequestLifecycleLogger(log_path=log_file).read_request_trace("req-e2e-54")
    states = [entry["state"] for entry in trace]
    assert states == ["accepted", "started", "completed"]
    assert trace[0]["prompt_chars"] == len("trace this request")
    assert "prompt" not in trace[0]
    assert trace[-1]["reason"] == "ok"
    assert trace[-1]["duration_ms"] >= 0
