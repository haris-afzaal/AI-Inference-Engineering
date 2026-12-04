import asyncio
import json
import logging
import signal
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from service.admission import BoundedAdmissionController, DeadlineExceededError, OverloadError
from service.lifecycle import ServiceLifecycle, ServiceState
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


def create_app(settings: Optional[ServiceSettings] = None) -> FastAPI:
    cfg = settings or validate_settings_or_raise()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = cfg
        app.state.is_ready = False
        app.state.in_flight = 0
        event_sink = getattr(app.state, "event_sink", None)
        lifecycle = ServiceLifecycle(log_path=cfg.drain_log_path)
        backend = FakeInferenceBackend(model_id=cfg.model_id)
        streaming_backend = StreamingBackend(model_id=cfg.model_id, event_sink=event_sink)
        admission = BoundedAdmissionController(
            max_concurrent=cfg.max_concurrent_requests,
            max_queue_size=cfg.max_queue_size,
            default_deadline_sec=cfg.default_deadline_sec,
            event_sink=event_sink,
        )
        app.state.lifecycle = lifecycle
        app.state.backend = backend
        app.state.streaming_backend = streaming_backend
        app.state.admission = admission

        await backend.load(delay_sec=cfg.startup_delay_sec)
        if not cfg.force_unready:
            lifecycle.mark_ready()
            app.state.is_ready = True
        logger.info(json.dumps({"event": "startup_complete", "model_id": cfg.model_id, "is_ready": app.state.is_ready}))

        drain_task: Optional[asyncio.Task] = None

        async def _drain_and_cleanup() -> None:
            report = await lifecycle.drain(cfg.drain_timeout_sec)
            if report.expired_in_flight > 0:
                for task in list(streaming_backend.active_tasks):
                    task.cancel()
                if streaming_backend.active_tasks:
                    await asyncio.gather(*streaming_backend.active_tasks, return_exceptions=True)

        def _begin_drain() -> None:
            nonlocal drain_task
            app.state.is_ready = False
            if drain_task is None or drain_task.done():
                if lifecycle.state in (ServiceState.STARTING, ServiceState.READY):
                    drain_task = asyncio.create_task(_drain_and_cleanup())

        loop = asyncio.get_running_loop()
        prev_handlers: dict[int, Any] = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    prev = signal.getsignal(sig)
                    prev_handlers[sig] = prev

                    def _make_handler(s: int, prev_handler: Any):
                        def _handler(signum: int, frame: Any) -> None:
                            app.state.is_ready = False
                            try:
                                loop.call_soon_threadsafe(_begin_drain)
                            except RuntimeError:
                                pass
                            if callable(prev_handler):
                                prev_handler(signum, frame)
                            elif prev_handler == signal.SIG_DFL:
                                signal.signal(s, signal.SIG_DFL)
                                signal.raise_signal(s)

                        return _handler

                    signal.signal(sig, _make_handler(sig, prev))
                except (ValueError, OSError):
                    pass

        try:
            yield
        finally:
            for sig, prev in prev_handlers.items():
                try:
                    signal.signal(sig, prev)
                except (ValueError, OSError):
                    pass
            app.state.is_ready = False
            if drain_task is not None:
                await drain_task
            else:
                await _drain_and_cleanup()
            for task in list(streaming_backend.active_tasks):
                task.cancel()
            if streaming_backend.active_tasks:
                await asyncio.gather(*streaming_backend.active_tasks, return_exceptions=True)
            await backend.unload()
            logger.info(json.dumps({"event": "shutdown_complete", "in_flight_remaining": app.state.in_flight}))

    app = FastAPI(title=cfg.app_name, lifespan=lifespan)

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

    @app.get("/healthz")
    async def healthz():
        lifecycle: Optional[ServiceLifecycle] = getattr(app.state, "lifecycle", None)
        if lifecycle is not None and not lifecycle.is_live():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_code": "SERVICE_STOPPED", "message": "Service is stopped"},
            )
        state_val = lifecycle.state.value if lifecycle is not None else "unknown"
        return {"status": "alive", "app": cfg.app_name, "state": state_val}

    @app.get("/readyz")
    async def readyz():
        lifecycle: Optional[ServiceLifecycle] = getattr(app.state, "lifecycle", None)
        ready = getattr(app.state, "is_ready", False) and (lifecycle is None or lifecycle.is_ready())
        if not ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_code": "SERVICE_UNREADY", "message": "Model backend is not ready"},
            )
        return {
            "status": "ready",
            "model_id": cfg.model_id,
            "in_flight": app.state.in_flight,
            "state": lifecycle.state.value if lifecycle is not None else "ready",
        }

    @app.post("/generate")
    async def generate(body: GenerateRequest, request: Request):
        lifecycle: Optional[ServiceLifecycle] = getattr(app.state, "lifecycle", None)
        ready = getattr(app.state, "is_ready", False) and (lifecycle is None or lifecycle.is_ready())
        if not ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_code": "SERVICE_UNREADY", "message": "Model backend is not ready"},
            )

        deadline_header = request.headers.get("X-Request-Deadline-Sec")
        req_deadline = None
        if deadline_header is not None:
            try:
                req_deadline = float(deadline_header)
                if req_deadline <= 0:
                    raise ValueError("Deadline must be positive")
            except ValueError:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error_code": "INVALID_DEADLINE",
                        "message": "X-Request-Deadline-Sec must be a positive number.",
                    },
                )

        if lifecycle is not None and not lifecycle.try_accept_request():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_code": "SERVICE_UNREADY", "message": "Model backend is not ready"},
            )

        if body.stream:
            async def _admitted_stream():
                try:
                    async with app.state.admission.admit(request.state.request_id, deadline_sec=req_deadline) as rem_sec:
                        app.state.in_flight += 1
                        decremented = False

                        def _decrement_in_flight() -> None:
                            nonlocal decremented
                            if not decremented:
                                decremented = True
                                app.state.in_flight = max(0, app.state.in_flight - 1)

                        try:
                            async for chunk in app.state.streaming_backend.stream_tokens(
                                request_id=request.state.request_id,
                                prompt=body.prompt,
                                num_chunks=body.num_chunks,
                                chunk_delay_sec=min(body.chunk_delay_sec, max(0.005, rem_sec / max(1, body.num_chunks + 1))),
                                fail_on_chunk=body.fail_on_chunk,
                                request=request,
                                on_finish=_decrement_in_flight,
                            ):
                                yield chunk
                        finally:
                            _decrement_in_flight()
                except OverloadError as exc:
                    err = {
                        "request_id": request.state.request_id,
                        "error_code": "OVERLOAD_REJECTED",
                        "message": str(exc),
                        "done": True,
                    }
                    yield json.dumps(err) + "\n"
                except DeadlineExceededError as exc:
                    err = {
                        "request_id": request.state.request_id,
                        "error_code": "REQUEST_DEADLINE_EXCEEDED",
                        "message": str(exc),
                        "done": True,
                    }
                    yield json.dumps(err) + "\n"
                finally:
                    if lifecycle is not None:
                        lifecycle.finish_request()

            return StreamingResponse(_admitted_stream(), media_type="application/x-ndjson")

        t0 = time.perf_counter()
        try:
            async with app.state.admission.admit(request.state.request_id, deadline_sec=req_deadline):
                app.state.in_flight += 1
                try:
                    output_text, tokens_gen = await app.state.backend.generate(body.prompt, body.max_new_tokens)
                finally:
                    app.state.in_flight = max(0, app.state.in_flight - 1)
        except OverloadError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "error_code": "OVERLOAD_REJECTED",
                    "message": str(exc),
                },
            )
        except DeadlineExceededError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail={
                    "error_code": "REQUEST_DEADLINE_EXCEEDED",
                    "message": str(exc),
                },
            )
        finally:
            if lifecycle is not None:
                lifecycle.finish_request()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return GenerateResponse(
            request_id=request.state.request_id,
            model_id=cfg.model_id,
            output_text=output_text,
            tokens_generated=tokens_gen,
            latency_ms=latency_ms,
        )

    return app


app = create_app()
