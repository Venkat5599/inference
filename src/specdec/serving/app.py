"""The HTTP layer: validation, streaming, errors and health."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from importlib.resources import files
from typing import Any, Protocol

from fastapi import Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from ..sampling import SamplingParams
from ..text import TextStream
from . import worker as w
from .metrics import Metrics
from .schema import ChatRequest

logger = logging.getLogger("specdec.server")
STATIC = files("specdec.serving") / "static"


class Codec(Protocol):
    """Text to tokens and back."""

    def encode_chat(self, messages: list[dict[str, str]]) -> list[int]: ...

    def decode(self, tokens: Any) -> str: ...


@dataclass(frozen=True)
class Settings:
    model: str
    max_length: int
    default_mode: str
    eos_ids: frozenset[int] = frozenset()
    default_max_tokens: int = 512
    timeout_s: float = 120.0
    grace_s: float = 10.0
    api_key: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


class ApiError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
        super().__init__(message)
        self.status, self.message, self.kind = status, message, kind

    @property
    def body(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": self.kind, "code": self.status}}

    def response(self) -> JSONResponse:
        headers = {"Retry-After": "1"} if self.status in (429, 503) else None
        return JSONResponse(self.body, self.status, headers)


def to_api_error(error: Exception) -> ApiError:
    match error:
        case ApiError():
            return error
        case w.Overloaded():
            return ApiError(429, str(error), "overloaded_error")
        case w.Closed():
            return ApiError(503, str(error), "unavailable_error")
        case w.DeadlineExceeded():
            return ApiError(504, str(error), "timeout_error")
        case ValueError():
            return ApiError(400, str(error))
        case _:  # The details are in the log. They may say too much for a client.
            return ApiError(500, "generation failed", "server_error")


class Generation:
    """One request, seen from the event loop."""

    def __init__(self, worker: w.Worker, request: w.Request, codec: Codec, stop: list[str]) -> None:
        self._worker = worker
        self._events: asyncio.Queue[w.Event] = asyncio.Queue()
        self._text = TextStream(codec.decode, stop)
        self._eos = request.eos_ids
        self.finish_reason = "length"
        loop = asyncio.get_running_loop()
        # What the caller received. The worker may be a round ahead when a stop string is found.
        self.new_tokens = self.accepted = self.drafted = 0

        def forward(event: w.Event) -> None:
            loop.call_soon_threadsafe(self._events.put_nowait, event)

        self.job = worker.submit(request, forward)

    async def rounds(self) -> AsyncIterator[tuple[list[str], w.Round | None]]:
        """Yield ``[drafted text, target text]`` per round, then any text held back."""
        # The worker checks the deadline between rounds. This also covers a long queue.
        deadline = self.job.submitted + self.job.request.timeout_s
        ended = False
        try:
            while True:
                left = max(0.0, deadline - time.monotonic()) + 0.5
                try:
                    event = await asyncio.wait_for(self._events.get(), left)
                except TimeoutError:
                    raise w.DeadlineExceeded("timed out while waiting") from None
                if isinstance(event, w.Finished):
                    ended = True
                    if event.error is not None:
                        raise event.error
                    yield ["", self._text.finish()], None
                    return
                self.new_tokens += len(event.tokens)
                self.accepted += event.accepted
                self.drafted += event.drafted
                drafted = self._text.push(event.tokens[: event.accepted])
                yield [drafted, self._text.push(event.tokens[event.accepted :])], event
                if self._text.stopped or event.tokens[-1] in self._eos:
                    self.finish_reason = "stop"
                if self._text.stopped:
                    return
        finally:  # Also runs when the client hangs up.
            if not ended:
                self._worker.cancel(self.job)


def create_app(worker: w.Worker, codec: Codec, settings: Settings) -> FastAPI:
    metrics = Metrics(lambda: worker.queue_depth)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await asyncio.to_thread(worker.close, settings.grace_s)

    app = FastAPI(title="specdec", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.exception_handler(ApiError)
    async def on_api_error(_: Request, error: ApiError) -> Response:
        return error.response()

    @app.exception_handler(RequestValidationError)
    async def on_invalid(_: Request, error: RequestValidationError) -> Response:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"] if part != "body")
        return ApiError(400, f"{where}: {first['msg']}" if where else first["msg"]).response()

    async def check_key(request: Request) -> None:
        if settings.api_key is None:
            return
        given = request.headers.get("authorization", "").removeprefix("Bearer ")
        if not secrets.compare_digest(given.encode(), settings.api_key.encode()):
            raise ApiError(401, "missing or wrong API key", "authentication_error")

    def prepare(body: ChatRequest) -> w.Request:
        if body.model not in (None, settings.model):
            raise ApiError(404, f"model {body.model!r} is not served here", "not_found_error")
        mode = body.speculation or settings.default_mode
        if mode not in worker.engines:
            raise ApiError(400, f"speculation must be one of {', '.join(worker.engines)}")
        # Cheap check before the tokenizer reads it. A token is rarely longer than this.
        if sum(len(m.text) for m in body.messages) > 32 * settings.max_length:
            raise ApiError(400, "the messages are too long")
        prompt = codec.encode_chat([{"role": m.role, "content": m.text} for m in body.messages])
        # The last token is returned but never cached, hence the + 1.
        room = settings.max_length - len(prompt) + 1
        asked = body.max_completion_tokens or body.max_tokens
        if room < 1 or (asked or 1) > room:
            raise ApiError(
                400,
                f"{len(prompt)} prompt tokens and {asked or 1} new ones do not fit in the "
                f"context of {settings.max_length} tokens",
            )
        return w.Request(
            prompt=prompt,
            max_new_tokens=asked or min(room, settings.default_max_tokens),
            params=SamplingParams(body.temperature, body.top_k, body.top_p),
            mode=mode,
            eos_ids=settings.eos_ids,
            seed=body.seed,
            timeout_s=settings.timeout_s,
        )

    def record(job: w.Job, request_id: str, outcome: str) -> None:
        metrics.observe(job, outcome)
        stats = job.stats
        logger.info(
            json.dumps(
                {
                    "id": request_id,
                    "outcome": outcome,
                    "mode": job.request.mode,
                    "prompt_tokens": stats.prompt_tokens,
                    "cached_tokens": stats.cached_tokens,
                    "new_tokens": stats.new_tokens,
                    "rounds": stats.rounds,
                    "accepted": stats.accepted,
                    "queued_ms": round(job.queued_s * 1000, 1),
                    "ttft_ms": round(stats.ttft_s * 1000, 1),
                    "total_ms": round(stats.total_s * 1000, 1),
                }
            )
        )

    def usage(done: Generation) -> dict[str, Any]:
        prompt_tokens = len(done.job.request.prompt)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": done.new_tokens,
            "total_tokens": prompt_tokens + done.new_tokens,
            "prompt_tokens_details": {"cached_tokens": done.job.stats.cached_tokens},
            "completion_tokens_details": {
                "accepted_prediction_tokens": done.accepted,
                "rejected_prediction_tokens": done.drafted - done.accepted,
            },
        }

    @app.post("/v1/chat/completions", dependencies=[Depends(check_key)])
    async def chat(body: ChatRequest) -> Response:
        try:
            generation = Generation(worker, prepare(body), codec, body.stops)
        except (w.Overloaded, w.Closed) as error:
            metrics.requests.labels(body.speculation or settings.default_mode, "refused").inc()
            raise to_api_error(error) from None
        job = generation.job
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        head = {"id": request_id, "created": int(time.time()), "model": settings.model}

        async def rounds() -> AsyncIterator[tuple[list[str], w.Round | None]]:
            """The rounds of this generation, with its outcome recorded however it ends."""
            outcome = "cancelled"
            source = generation.rounds()
            try:
                async for item in source:
                    yield item
                outcome = "ok"
            except Exception as error:
                outcome = to_api_error(error).kind
                raise
            finally:
                await source.aclose()  # type: ignore[attr-defined]
                record(job, request_id, outcome)

        if not body.stream:
            text = ""
            try:
                async for pieces, _ in rounds():
                    text += "".join(pieces)
            except Exception as error:
                raise to_api_error(error) from None
            choice = {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": generation.finish_reason,
            }
            return JSONResponse(
                {
                    **head,
                    "object": "chat.completion",
                    "choices": [choice],
                    "usage": usage(generation),
                }
            )

        def event(delta: dict[str, str], reason: str | None = None, **extra: Any) -> str:
            choice = {"index": 0, "delta": delta, "finish_reason": reason}
            chunk = {**head, "object": "chat.completion.chunk", "choices": [choice], **extra}
            return f"data: {json.dumps(chunk)}\n\n"

        async def stream() -> AsyncIterator[str]:
            source = rounds()
            try:
                yield event({"role": "assistant", "content": ""})
                async for pieces, info in source:
                    extra: dict[str, Any] = {}
                    if body.trace and info is not None:
                        extra["specdec"] = {
                            "drafted_text": pieces[0],
                            "target_text": pieces[1],
                            "tokens": len(info.tokens),
                            "accepted": info.accepted,
                            "drafted": info.drafted,
                            "at_ms": round(info.at_s * 1000, 2),
                        }
                    if extra or any(pieces):
                        yield event({"content": "".join(pieces)}, **extra)
                yield event({}, generation.finish_reason)
                if body.stream_options and body.stream_options.include_usage:
                    last = {**head, "object": "chat.completion.chunk", "choices": []}
                    yield f"data: {json.dumps({**last, 'usage': usage(generation)})}\n\n"
            except Exception as error:  # Too late for a status code.
                yield f"data: {json.dumps(to_api_error(error).body)}\n\n"
            finally:
                await source.aclose()  # type: ignore[attr-defined]
            yield "data: [DONE]\n\n"

        # The buffering header stops nginx from collecting the stream.
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)

    @app.get("/v1/models", dependencies=[Depends(check_key)])
    async def models() -> dict[str, Any]:
        model = {
            "id": settings.model,
            "object": "model",
            "owned_by": "specdec",
            "max_model_len": settings.max_length,
            "speculation": {"default": settings.default_mode, "modes": list(worker.engines)},
            **settings.details,
        }
        return {"object": "list", "data": [model]}

    @app.get("/healthz")
    async def health() -> Response:
        """Fails when only a restart can help."""
        return JSONResponse({"healthy": worker.healthy}, 200 if worker.healthy else 503)

    @app.get("/readyz")
    async def ready() -> Response:
        """Fails when no new requests should be sent here."""
        return JSONResponse({"ready": worker.accepting}, 200 if worker.accepting else 503)

    @app.get("/metrics")
    async def prometheus() -> Response:
        return Response(metrics.render(), media_type="text/plain; version=0.0.4")

    if settings.api_key is None:  # The page has no way to enter a key.
        page = (STATIC / "index.html").read_text(encoding="utf-8")
        recording = (STATIC / "recording.json").read_bytes()
        font = (STATIC / "Karrik-Regular.woff2").read_bytes()

        @app.get("/")
        async def demo() -> Response:
            return HTMLResponse(page)

        @app.get("/recording.json")
        async def demo_recording() -> Response:
            return Response(recording, media_type="application/json")

        @app.get("/karrik.woff2")
        async def demo_font() -> Response:
            return Response(font, media_type="font/woff2")

    return app
