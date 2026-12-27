"""One thread that owns the models, fed by a bounded queue.

The GPU runs one request at a time, so everything around it is about waiting well: a full queue
refuses new work at once, a cancelled request frees its place, and a deadline covers the time
spent waiting as well as the time spent generating.

Nothing here knows about HTTP.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from ..engine import RequestStats, SpeculativeEngine
from ..sampling import SamplingParams

logger = logging.getLogger("specdec.worker")


class Overloaded(Exception):
    """The queue is full."""


class Closed(Exception):
    """The worker is shutting down."""


class DeadlineExceeded(Exception):
    """The request ran out of time."""


class Cancelled(Exception):
    """The caller gave up on the request."""


@dataclass(frozen=True)
class Request:
    prompt: list[int]
    max_new_tokens: int
    params: SamplingParams
    mode: str
    eos_ids: frozenset[int] = frozenset()
    seed: int | None = None
    timeout_s: float = 120.0


@dataclass(frozen=True)
class Round:
    """The tokens of one target pass. The first ``accepted`` of them were drafted."""

    tokens: list[int]
    accepted: int
    drafted: int
    at_s: float  # Since generation started.


@dataclass(frozen=True)
class Finished:
    """The last event of a request. ``error`` is None if it ran to its end."""

    error: Exception | None = None


Event = Round | Finished
OnEvent = Callable[[Event], None]


@dataclass(eq=False)
class Job:
    request: Request
    on_event: OnEvent
    stats: RequestStats = field(default_factory=RequestStats)
    submitted: float = field(default_factory=time.monotonic)
    queued_s: float = 0.0
    cancelled: threading.Event = field(default_factory=threading.Event)

    @property
    def expired(self) -> bool:
        return time.monotonic() - self.submitted > self.request.timeout_s


class Worker:
    """Runs jobs in order of arrival. ``engines`` maps a mode name to an engine.

    The engines may share models. ``on_event`` is called from the worker thread, and the last
    call for every accepted job is a ``Finished``.
    """

    # An engine that keeps failing is broken for good, for example after a CUDA assertion.
    MAX_FAILURES = 3

    def __init__(self, engines: Mapping[str, SpeculativeEngine], max_queue: int = 16) -> None:
        if not engines or max_queue < 1:
            raise ValueError("need at least one engine and room for one waiting request")
        self.engines = dict(engines)
        self.max_queue = max_queue
        self._waiting: deque[Job] = deque()
        self._running: Job | None = None
        self._changed = threading.Condition()
        self._closing = False
        self._failures = 0
        self._last_mode: str | None = None
        self._thread = threading.Thread(target=self._loop, name="specdec-worker", daemon=True)
        self._thread.start()

    @property
    def healthy(self) -> bool:
        return self._thread.is_alive() and self._failures < self.MAX_FAILURES

    @property
    def accepting(self) -> bool:
        return self.healthy and not self._closing

    @property
    def queue_depth(self) -> int:
        return len(self._waiting)

    def submit(self, request: Request, on_event: OnEvent) -> Job:
        if request.mode not in self.engines:
            raise ValueError(f"unknown mode {request.mode!r}")
        job = Job(request, on_event)
        with self._changed:
            if self._closing:
                raise Closed("the server is shutting down")
            if len(self._waiting) >= self.max_queue:
                raise Overloaded(f"{self.max_queue} requests are already waiting")
            self._waiting.append(job)
            self._changed.notify()
        return job

    def cancel(self, job: Job) -> None:
        """Stop a job. A running one ends after its current round. Safe to call at any time."""
        job.cancelled.set()
        with self._changed:
            try:
                self._waiting.remove(job)
            except ValueError:
                return  # Running or finished: the worker thread deals with it.
        self._emit(job, Finished(Cancelled()))

    def close(self, grace_s: float = 10.0) -> None:
        """Refuse new jobs, give accepted ones ``grace_s`` seconds, then cancel the rest."""
        with self._changed:
            self._closing = True
            self._changed.notify()
        self._thread.join(grace_s)
        if self._thread.is_alive():
            with self._changed:
                left = [*self._waiting, *([self._running] if self._running else [])]
            for job in left:
                self.cancel(job)
            self._thread.join(grace_s)

    def _loop(self) -> None:
        while True:
            with self._changed:
                self._running = None
                while not self._waiting and not self._closing:
                    self._changed.wait()
                if not self._waiting:
                    return
                job = self._running = self._waiting.popleft()
            job.queued_s = time.monotonic() - job.submitted
            self._emit(job, Finished(self._run(job)))

    def _run(self, job: Job) -> Exception | None:
        request = job.request
        engine = self.engines[request.mode]
        if request.mode != self._last_mode:
            engine.reset()  # Another engine has used the shared models since.
            self._last_mode = request.mode
        rounds = engine.stream(
            request.prompt,
            request.max_new_tokens,
            request.params,
            eos_ids=request.eos_ids,
            seed=request.seed,
            stats=job.stats,
        )
        try:
            if job.expired:
                return DeadlineExceeded("timed out while waiting in the queue")
            drafted = 0
            for tokens in rounds:
                accepted = min(job.stats.accepted_per_round[-1], len(tokens))
                event = Round(tokens, accepted, job.stats.drafted - drafted, job.stats.total_s)
                drafted = job.stats.drafted
                self._emit(job, event)
                if job.cancelled.is_set():
                    return Cancelled()
                if job.expired:
                    return DeadlineExceeded(f"timed out after {request.timeout_s:g} s")
        except ValueError as error:  # A request the engine refuses, such as one that is too long.
            engine.reset()
            return error
        except Exception as error:
            logger.exception("generation failed")
            engine.reset()
            self._failures += 1
            return error
        self._failures = 0
        return None

    def _emit(self, job: Job, event: Event) -> None:
        try:
            job.on_event(event)
        except Exception:  # A broken listener must not take the worker down with it.
            job.cancelled.set()
            logger.warning("dropping a request whose listener failed", exc_info=True)
