from __future__ import annotations

import json
import time
from enum import Enum
from pathlib import Path
from typing import Any


class RequestState(str, Enum):
    ACCEPTED = "accepted"
    QUEUED = "queued"
    STARTED = "started"
    FIRST_CHUNK = "first_chunk"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    REJECTED = "rejected"
    FAILED = "failed"


TERMINAL_STATES = frozenset(
    {
        RequestState.COMPLETED,
        RequestState.CANCELLED,
        RequestState.TIMED_OUT,
        RequestState.REJECTED,
        RequestState.FAILED,
    }
)

FORBIDDEN_FIELDS = frozenset({"prompt", "raw_prompt", "input_text", "user_prompt"})


class RequestLifecycleLogger:
    """Emits bounded, structured JSONL records for every request lifecycle state."""

    def __init__(self, log_path: str | Path = "logs/day54-request.jsonl") -> None:
        self._log_path = Path(log_path)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def log_path(self) -> Path:
        return self._log_path

    def log_transition(
        self,
        request_id: str,
        state: RequestState | str,
        *,
        model_id: str | None = None,
        prompt_chars: int | None = None,
        tokens_generated: int | None = None,
        duration_ms: float | None = None,
        reason: str | None = None,
        error_code: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        req_state = RequestState(state) if not isinstance(state, RequestState) else state

        if req_state in TERMINAL_STATES:
            if not reason:
                raise ValueError(f"Terminal state '{req_state.value}' requires a non-empty reason.")
            if duration_ms is None or duration_ms < 0:
                raise ValueError(f"Terminal state '{req_state.value}' requires a non-negative duration_ms.")

        record: dict[str, Any] = {
            "ts": round(time.time(), 4),
            "request_id": request_id,
            "state": req_state.value,
        }
        if model_id is not None:
            record["model_id"] = model_id
        if prompt_chars is not None:
            record["prompt_chars"] = prompt_chars
        if tokens_generated is not None:
            record["tokens_generated"] = tokens_generated
        if duration_ms is not None:
            record["duration_ms"] = round(duration_ms, 3)
        if reason is not None:
            record["reason"] = reason
        if error_code is not None:
            record["error_code"] = error_code

        if extra:
            bad_keys = FORBIDDEN_FIELDS.intersection(extra.keys())
            if bad_keys:
                raise ValueError(f"Forbidden high-cardinality/PII fields in log: {sorted(bad_keys)}")
            record.update(extra)

        with self._log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record

    def read_request_trace(self, request_id: str) -> list[dict[str, Any]]:
        if not self._log_path.exists():
            return []
        trace: list[dict[str, Any]] = []
        for line in self._log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("request_id") == request_id:
                trace.append(entry)
        return trace
