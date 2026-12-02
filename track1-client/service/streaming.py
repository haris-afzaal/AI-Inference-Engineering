import asyncio
import json
import logging
import time
from typing import AsyncGenerator, Callable, Optional

from fastapi import Request

logger = logging.getLogger("inference.service")


class StreamingGenerationError(RuntimeError):
    """Raised when the inference backend fails mid-stream."""


class StreamingBackend:
    """Async streaming backend that tracks active tasks and cleans up on cancellation."""

    def __init__(self, model_id: str, event_sink: Optional[Callable[[dict], None]] = None):
        self.model_id = model_id
        self.active_tasks: set[asyncio.Task] = set()
        self.event_sink = event_sink

    def _emit_event(self, payload: dict) -> None:
        line = json.dumps(payload)
        logger.info(line)
        if self.event_sink is not None:
            self.event_sink(payload)

    async def _produce_chunks(
        self,
        queue: asyncio.Queue,
        request_id: str,
        prompt: str,
        num_chunks: int,
        chunk_delay_sec: float,
        fail_on_chunk: Optional[int] = None,
    ) -> None:
        try:
            for idx in range(1, num_chunks + 1):
                if chunk_delay_sec > 0:
                    await asyncio.sleep(chunk_delay_sec)

                if fail_on_chunk is not None and idx == fail_on_chunk:
                    raise StreamingGenerationError(f"Simulated backend failure at chunk {idx}")

                chunk = {
                    "request_id": request_id,
                    "model_id": self.model_id,
                    "chunk_index": idx,
                    "total_chunks": num_chunks,
                    "token": f"tok_{idx}_{prompt[:12]}",
                    "done": idx == num_chunks,
                }
                await queue.put(("chunk", chunk))
                self._emit_event({
                    "event": "chunk_emitted",
                    "request_id": request_id,
                    "chunk_index": idx,
                })
            await queue.put(("done", None))
        except asyncio.CancelledError:
            self._emit_event({
                "event": "backend_task_cancelled",
                "request_id": request_id,
            })
            raise
        except Exception as exc:
            await queue.put(("error", exc))
        finally:
            self._emit_event({
                "event": "backend_task_cleanup",
                "request_id": request_id,
            })

    async def stream_tokens(
        self,
        request_id: str,
        prompt: str,
        num_chunks: int = 5,
        chunk_delay_sec: float = 0.02,
        fail_on_chunk: Optional[int] = None,
        request: Optional[Request] = None,
        on_finish: Optional[Callable[[], None]] = None,
    ) -> AsyncGenerator[str, None]:
        t0 = time.perf_counter()
        queue: asyncio.Queue = asyncio.Queue()
        task = asyncio.create_task(
            self._produce_chunks(
                queue=queue,
                request_id=request_id,
                prompt=prompt,
                num_chunks=num_chunks,
                chunk_delay_sec=chunk_delay_sec,
                fail_on_chunk=fail_on_chunk,
            ),
            name=f"stream-{request_id}",
        )
        self.active_tasks.add(task)
        task.add_done_callback(self.active_tasks.discard)

        emitted = 0
        terminal_state = "unknown"
        self._emit_event({"event": "stream_started", "request_id": request_id, "num_chunks": num_chunks})

        try:
            while True:
                if request is not None and await request.is_disconnected():
                    terminal_state = "client_disconnected"
                    self._emit_event({
                        "event": "stream_client_disconnected",
                        "request_id": request_id,
                        "chunks_emitted": emitted,
                    })
                    break

                try:
                    kind, payload = await asyncio.wait_for(queue.get(), timeout=0.05)
                except asyncio.TimeoutError:
                    continue

                if kind == "chunk":
                    emitted += 1
                    yield json.dumps(payload) + "\n"
                elif kind == "done":
                    terminal_state = "completed"
                    break
                elif kind == "error":
                    terminal_state = "backend_error"
                    err_payload = {
                        "request_id": request_id,
                        "error_code": "BACKEND_STREAM_ERROR",
                        "message": str(payload),
                        "done": True,
                    }
                    yield json.dumps(err_payload) + "\n"
                    break
        except (asyncio.CancelledError, GeneratorExit):
            terminal_state = "cancelled"
            self._emit_event({
                "event": "stream_generator_cancelled",
                "request_id": request_id,
                "chunks_emitted": emitted,
            })
            raise
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            self.active_tasks.discard(task)
            if on_finish is not None:
                on_finish()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self._emit_event({
                "event": "stream_terminated",
                "request_id": request_id,
                "terminal_state": terminal_state,
                "chunks_emitted": emitted,
                "latency_ms": elapsed_ms,
                "active_tasks_remaining": len(self.active_tasks),
            })
