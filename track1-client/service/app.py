import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from service.admission import BoundedAdmissionController, DeadlineExceededError, OverloadError
from service.lifecycle import ServiceLifecycle, ServiceState
from service.logging import RequestLifecycleLogger, RequestState
from service.metrics import ServiceMetrics
from service.settings import ServiceSettings, validate_settings_or_raise
from service.streaming import StreamingBackend

logger = logging.getLogger("inference.service")
logging.basicConfig(level=logging.INFO, format="%(message)s")


class FakeInferenceBackend:
    """Deterministic fake backend interface for contract and lifecycle verification."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.loaded = False

    async def load(self, delay_sec: float = 0.0) -> None:
        if delay_sec > 0:
            await asyncio.sleep(delay_sec)
        self.loaded = True

    async def unload(self) -> None:
        self.loaded = False

    async def generate(self, prompt: str, max_new_tokens: int) -> tuple[str, int]:
        await asyncio.sleep(0.005)
        generated_tokens = min(max_new_tokens, max(1, len(prompt.split()) + 3))
        text = f"[{self.model_id}] Echo({generated_tokens} tok): {prompt[:64]}"
        return text, generated_tokens


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Non-empty input prompt")
    max_new_tokens: int = Field(default=32, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    stream: bool = Field(default=False)
    num_chunks: int = Field(default=5, ge=1, le=100)
    chunk_delay_sec: float = Field(default=0.02, ge=0.0, le=5.0)
    fail_on_chunk: Optional[int] = Field(default=None, ge=1)


class GenerateResponse(BaseModel):
    request_id: str
    model_id: str
    output_text: str
    tokens_generated: int
    latency_ms: float


class ErrorDetail(BaseModel):
    request_id: str
    error_code: str
    message: str


def _read_rss_bytes() -> int:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            rss_pages = int(fh.read().split()[1])
        return rss_pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return 0


def create_app(settings: Optional[ServiceSettings] = None) -> FastAPI:
    cfg = settings or validate_settings_or_raise()
    drain_timeout_sec = float(os.getenv("INFERENCE_DRAIN_TIMEOUT_SEC", "5.0"))
    request_log_path = os.getenv("INFERENCE_REQUEST_LOG_PATH", "logs/day54-request.jsonl")
    metrics = ServiceMetrics(model_id=cfg.model_id, device="cpu_fallback")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = cfg
        app.state.metrics = metrics
        lifecycle = ServiceLifecycle(log_path="logs/day53-drain.jsonl")
        req_logger = RequestLifecycleLogger(log_path=request_log_path)
        app.state.lifecycle = lifecycle
        app.state.request_logger = req_logger
        app.state.is_ready = False
        app.state.in_flight = 0
        event_sink = getattr(app.state, "event_sink", None)
        backend = FakeInferenceBackend(model_id=cfg.model_id)
        streaming_backend = StreamingBackend(model_id=cfg.model_id, event_sink=event_sink)
        admission = BoundedAdmissionController(
            max_concurrent=cfg.max_concurrent_requests,
            max_queue_size=cfg.max_queue_size,
            default_deadline_sec=cfg.default_deadline_sec,
            event_sink=event_sink,
        )
        app.state.backend = backend
        app.state.streaming_backend = streaming_backend
        app.state.admission = admission

        await backend.load(delay_sec=cfg.startup_delay_sec)
        if not cfg.force_unready:
            lifecycle.mark_ready()
            app.state.is_ready = True
        metrics.set_memory_bytes("rss", _read_rss_bytes())
        logger.info(
            json.dumps(
                {
                    "event": "startup_complete",
                    "model_id": cfg.model_id,
                    "state": lifecycle.state.value,
                    "is_ready": lifecycle.is_ready(),
                }
            )
        )
        try:
            yield
        finally:
            app.state.is_ready = False
            report = await lifecycle.drain(timeout_sec=drain_timeout_sec)
            for task in list(streaming_backend.active_tasks):
                task.cancel()
            if streaming_backend.active_tasks:
                await asyncio.gather(*streaming_backend.active_tasks, return_exceptions=True)
            await backend.unload()
            logger.info(
                json.dumps(
                    {
                        "event": "shutdown_complete",
                        "drain_report": asdict(report),
                        "in_flight_remaining": lifecycle.in_flight,
                    }
                )
            )

    app = FastAPI(title=cfg.app_name, lifespan=lifespan)
    app.state.metrics = metrics

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        req_id = getattr(request.state, "request_id", "req-unknown")
        if request.url.path == "/generate":
            metrics.record_request("/generate", "rejected")
            metrics.record_error("VALIDATION_ERROR")
        payload = ErrorDetail(
            request_id=req_id,
            error_code="VALIDATION_ERROR",
            message=f"Invalid request payload: {exc.errors()[0].get('msg', 'validation failed')}",
        )
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content=payload.model_dump())

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        req_id = getattr(request.state, "request_id", "req-unknown")
        detail = exc.detail if isinstance(exc.detail, dict) else {"error_code": "HTTP_ERROR", "message": str(exc.detail)}
        payload = ErrorDetail(
            request_id=req_id,
            error_code=detail.get("error_code", "HTTP_ERROR"),
            message=detail.get("message", "Request failed"),
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.get("/metrics")
    async def get_metrics():
        admission = getattr(app.state, "admission", None)
        queued = getattr(getattr(admission, "stats", None), "queued", 0)
        metrics.set_queue_depth(queued)
        metrics.set_memory_bytes("rss", _read_rss_bytes())
        body, content_type = metrics.render_latest()
        return Response(content=body, media_type=content_type)

    @app.get("/healthz")
    async def healthz():
        lifecycle: ServiceLifecycle = app.state.lifecycle
        if not lifecycle.is_live():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_code": "SERVICE_STOPPED", "message": "Service has stopped"},
            )
        return {"status": "alive", "state": lifecycle.state.value, "app": cfg.app_name}

    @app.get("/readyz")
    async def readyz():
        lifecycle: ServiceLifecycle = app.state.lifecycle
        if not lifecycle.is_ready():
            code = "SERVICE_DRAINING" if lifecycle.state == ServiceState.DRAINING else "MODEL_NOT_READY"
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_code": code, "message": f"Service is in state '{lifecycle.state.value}'"},
            )
        return {
            "status": "ready",
            "state": lifecycle.state.value,
            "model_id": cfg.model_id,
            "in_flight": lifecycle.in_flight,
        }

    @app.post("/generate")
    async def generate(body: GenerateRequest, request: Request):
        t0 = time.perf_counter()
        req_id = request.state.request_id
        lifecycle: ServiceLifecycle = app.state.lifecycle
        req_logger: RequestLifecycleLogger = app.state.request_logger

        req_logger.log_transition(
            req_id,
            RequestState.ACCEPTED,
            model_id=cfg.model_id,
            prompt_chars=len(body.prompt),
        )

        def _elapsed_ms() -> float:
            return (time.perf_counter() - t0) * 1000.0

        if not lifecycle.is_ready():
            code = "SERVICE_DRAINING" if lifecycle.state == ServiceState.DRAINING else "SERVICE_UNAVAILABLE"
            metrics.record_request("/generate", "rejected")
            metrics.record_error(code)
            req_logger.log_transition(
                req_id,
                RequestState.REJECTED,
                model_id=cfg.model_id,
                duration_ms=_elapsed_ms(),
                reason=f"service_state_{lifecycle.state.value}",
                error_code=code,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_code": code, "message": f"Service is not ready (state={lifecycle.state.value})"},
            )

        if len(body.prompt) > cfg.max_prompt_chars:
            metrics.record_request("/generate", "rejected")
            metrics.record_error("PROMPT_TOO_LONG")
            req_logger.log_transition(
                req_id,
                RequestState.REJECTED,
                model_id=cfg.model_id,
                duration_ms=_elapsed_ms(),
                reason="prompt_too_long",
                error_code="PROMPT_TOO_LONG",
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "PROMPT_TOO_LONG",
                    "message": f"Prompt length {len(body.prompt)} exceeds max_prompt_chars={cfg.max_prompt_chars}.",
                },
            )
        if body.max_new_tokens > cfg.max_new_tokens:
            metrics.record_request("/generate", "rejected")
            metrics.record_error("MAX_TOKENS_EXCEEDED")
            req_logger.log_transition(
                req_id,
                RequestState.REJECTED,
                model_id=cfg.model_id,
                duration_ms=_elapsed_ms(),
                reason="max_tokens_exceeded",
                error_code="MAX_TOKENS_EXCEEDED",
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "MAX_TOKENS_EXCEEDED",
                    "message": f"Requested max_new_tokens={body.max_new_tokens} exceeds limit={cfg.max_new_tokens}.",
                },
            )

        deadline_header = request.headers.get("X-Request-Deadline-Sec")
        req_deadline = None
        if deadline_header is not None:
            try:
                req_deadline = float(deadline_header)
                if req_deadline <= 0:
                    raise ValueError("Deadline must be positive")
            except ValueError:
                metrics.record_request("/generate", "rejected")
                metrics.record_error("INVALID_DEADLINE")
                req_logger.log_transition(
                    req_id,
                    RequestState.REJECTED,
                    model_id=cfg.model_id,
                    duration_ms=_elapsed_ms(),
                    reason="invalid_deadline",
                    error_code="INVALID_DEADLINE",
                )
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error_code": "INVALID_DEADLINE",
                        "message": "X-Request-Deadline-Sec must be a positive number.",
                    },
                )

        if not lifecycle.try_accept_request():
            metrics.record_request("/generate", "rejected")
            metrics.record_error("SERVICE_DRAINING")
            req_logger.log_transition(
                req_id,
                RequestState.REJECTED,
                model_id=cfg.model_id,
                duration_ms=_elapsed_ms(),
                reason="service_draining",
                error_code="SERVICE_DRAINING",
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_code": "SERVICE_DRAINING", "message": "Service is draining and rejecting new requests"},
            )
        app.state.in_flight = lifecycle.in_flight
        metrics.inc_stage("in_flight")

        if body.stream:
            finished = False

            def _finish_once() -> None:
                nonlocal finished
                if not finished:
                    finished = True
                    lifecycle.finish_request()
                    app.state.in_flight = lifecycle.in_flight
                    metrics.dec_stage("in_flight")

            async def _admitted_stream():
                chunks_sent = 0
                terminal_logged = False
                try:
                    async with app.state.admission.admit(req_id, deadline_sec=req_deadline) as rem_sec:
                        req_logger.log_transition(req_id, RequestState.STARTED, model_id=cfg.model_id)
                        async for chunk in app.state.streaming_backend.stream_tokens(
                            request_id=req_id,
                            prompt=body.prompt,
                            num_chunks=body.num_chunks,
                            chunk_delay_sec=min(body.chunk_delay_sec, max(0.005, rem_sec / max(1, body.num_chunks + 1))),
                            fail_on_chunk=body.fail_on_chunk,
                            request=request,
                            on_finish=_finish_once,
                        ):
                            chunks_sent += 1
                            if chunks_sent == 1:
                                req_logger.log_transition(
                                    req_id,
                                    RequestState.FIRST_CHUNK,
                                    model_id=cfg.model_id,
                                    duration_ms=_elapsed_ms(),
                                )
                            yield chunk
                    metrics.record_request("/generate", "completed", output_tokens=chunks_sent)
                    req_logger.log_transition(
                        req_id,
                        RequestState.COMPLETED,
                        model_id=cfg.model_id,
                        tokens_generated=chunks_sent,
                        duration_ms=_elapsed_ms(),
                        reason="stream_completed",
                    )
                    terminal_logged = True
                except OverloadError as exc:
                    _finish_once()
                    metrics.record_request("/generate", "rejected")
                    metrics.record_error("OVERLOAD_REJECTED")
                    req_logger.log_transition(
                        req_id,
                        RequestState.REJECTED,
                        model_id=cfg.model_id,
                        duration_ms=_elapsed_ms(),
                        reason="overload",
                        error_code="OVERLOAD_REJECTED",
                    )
                    terminal_logged = True
                    err = {
                        "request_id": req_id,
                        "error_code": "OVERLOAD_REJECTED",
                        "message": str(exc),
                        "done": True,
                    }
                    yield json.dumps(err) + "\n"
                except DeadlineExceededError as exc:
                    _finish_once()
                    metrics.record_request("/generate", "timed_out")
                    metrics.record_error("REQUEST_DEADLINE_EXCEEDED")
                    req_logger.log_transition(
                        req_id,
                        RequestState.TIMED_OUT,
                        model_id=cfg.model_id,
                        duration_ms=_elapsed_ms(),
                        reason="deadline_exceeded",
                        error_code="REQUEST_DEADLINE_EXCEEDED",
                    )
                    terminal_logged = True
                    err = {
                        "request_id": req_id,
                        "error_code": "REQUEST_DEADLINE_EXCEEDED",
                        "message": str(exc),
                        "done": True,
                    }
                    yield json.dumps(err) + "\n"
                except asyncio.CancelledError:
                    _finish_once()
                    if not terminal_logged:
                        metrics.record_request("/generate", "cancelled", output_tokens=chunks_sent)
                        req_logger.log_transition(
                            req_id,
                            RequestState.CANCELLED,
                            model_id=cfg.model_id,
                            tokens_generated=chunks_sent,
                            duration_ms=_elapsed_ms(),
                            reason="client_cancelled",
                        )
                        terminal_logged = True
                    raise
                except Exception as exc:
                    _finish_once()
                    if not terminal_logged:
                        metrics.record_request("/generate", "failed", output_tokens=chunks_sent)
                        metrics.record_error("STREAM_BACKEND_ERROR")
                        req_logger.log_transition(
                            req_id,
                            RequestState.FAILED,
                            model_id=cfg.model_id,
                            tokens_generated=chunks_sent,
                            duration_ms=_elapsed_ms(),
                            reason=type(exc).__name__,
                            error_code="STREAM_BACKEND_ERROR",
                        )
                        terminal_logged = True
                    raise
                finally:
                    _finish_once()

            return StreamingResponse(_admitted_stream(), media_type="application/x-ndjson")

        try:
            async with app.state.admission.admit(req_id, deadline_sec=req_deadline):
                req_logger.log_transition(req_id, RequestState.STARTED, model_id=cfg.model_id)
                output_text, tokens_gen = await app.state.backend.generate(body.prompt, body.max_new_tokens)
        except OverloadError as exc:
            metrics.record_request("/generate", "rejected")
            metrics.record_error("OVERLOAD_REJECTED")
            req_logger.log_transition(
                req_id,
                RequestState.REJECTED,
                model_id=cfg.model_id,
                duration_ms=_elapsed_ms(),
                reason="overload",
                error_code="OVERLOAD_REJECTED",
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={"error_code": "OVERLOAD_REJECTED", "message": str(exc)},
            )
        except DeadlineExceededError as exc:
            metrics.record_request("/generate", "timed_out")
            metrics.record_error("REQUEST_DEADLINE_EXCEEDED")
            req_logger.log_transition(
                req_id,
                RequestState.TIMED_OUT,
                model_id=cfg.model_id,
                duration_ms=_elapsed_ms(),
                reason="deadline_exceeded",
                error_code="REQUEST_DEADLINE_EXCEEDED",
            )
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail={"error_code": "REQUEST_DEADLINE_EXCEEDED", "message": str(exc)},
            )
        except Exception as exc:
            metrics.record_request("/generate", "failed")
            metrics.record_error("BACKEND_ERROR")
            req_logger.log_transition(
                req_id,
                RequestState.FAILED,
                model_id=cfg.model_id,
                duration_ms=_elapsed_ms(),
                reason=type(exc).__name__,
                error_code="BACKEND_ERROR",
            )
            raise
        finally:
            lifecycle.finish_request()
            app.state.in_flight = lifecycle.in_flight
            metrics.dec_stage("in_flight")

        latency_ms = round(_elapsed_ms(), 3)
        metrics.record_request("/generate", "completed", output_tokens=tokens_gen)
        req_logger.log_transition(
            req_id,
            RequestState.COMPLETED,
            model_id=cfg.model_id,
            tokens_generated=tokens_gen,
            duration_ms=latency_ms,
            reason="ok",
        )

        return GenerateResponse(
            request_id=req_id,
            model_id=cfg.model_id,
            output_text=output_text,
            tokens_generated=tokens_gen,
            latency_ms=latency_ms,
        )

    return app


app = create_app()
