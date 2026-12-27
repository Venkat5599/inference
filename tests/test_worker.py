"""Queueing, cancellation, deadlines, failure and shutdown."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import replace

import pytest

from specdec.drafters import ModelDrafter
from specdec.engine import SpeculativeEngine
from specdec.policy import FixedK
from specdec.sampling import SamplingParams
from specdec.serving import worker as w
from toy import ToyModel, reference_greedy

PROMPT = [3, 1, 4, 1, 5]
REQUEST = w.Request(PROMPT, 40, SamplingParams(), "spec")
WAIT = 20.0


class Gate(ToyModel):
    """A model that waits for permission, so that tests decide when the worker is busy."""

    def __init__(self) -> None:
        super().__init__()
        self.open = threading.Event()
        self.entered = threading.Event()
        self.fail: Exception | None = None

    def forward(self, ids, keep):  # type: ignore[no-untyped-def]
        self.entered.set()
        assert self.open.wait(WAIT)
        if self.fail:
            raise self.fail
        return super().forward(ids, keep)


class Listener:
    def __init__(self) -> None:
        self.rounds: list[w.Round] = []
        self.finished: list[w.Finished] = []
        self.done = threading.Event()

    def __call__(self, event: w.Event) -> None:
        if isinstance(event, w.Round):
            self.rounds.append(event)
        else:
            self.finished.append(event)
            self.done.set()

    def result(self) -> Exception | None:
        assert self.done.wait(WAIT)
        assert len(self.finished) == 1, "exactly one final event"
        return self.finished[0].error

    @property
    def tokens(self) -> list[int]:
        return [t for r in self.rounds for t in r.tokens]


@pytest.fixture
def gate() -> Gate:
    return Gate()


@pytest.fixture
def worker(gate: Gate) -> Iterator[w.Worker]:
    engines = {
        "none": SpeculativeEngine(gate, reuse_prefix=True),
        "spec": SpeculativeEngine(
            gate, ModelDrafter(ToyModel(drift=0.5)), FixedK(4), reuse_prefix=True
        ),
    }
    worker = w.Worker(engines, max_queue=2)
    yield worker
    gate.open.set()
    worker.close(WAIT)


def test_engines_that_share_a_model_do_not_mix_up_its_cache(gate: Gate, worker: w.Worker) -> None:
    gate.open.set()
    expected = reference_greedy(ToyModel(), PROMPT, 40)
    for mode in ("spec", "none", "none", "spec", "spec"):
        listener = Listener()
        worker.submit(replace(REQUEST, mode=mode), listener)
        assert listener.result() is None
        assert listener.tokens == expected
        assert all(0 <= r.accepted <= r.drafted for r in listener.rounds)


def test_full_queue_refuses_and_cancel_frees_a_place(gate: Gate, worker: w.Worker) -> None:
    running, *waiting = [Listener() for _ in range(3)]
    worker.submit(REQUEST, running)
    assert gate.entered.wait(WAIT)
    jobs = [worker.submit(REQUEST, listener) for listener in waiting]
    assert worker.queue_depth == 2
    with pytest.raises(w.Overloaded):
        worker.submit(REQUEST, Listener())
    worker.cancel(jobs[0])
    assert isinstance(waiting[0].result(), w.Cancelled)
    late = Listener()
    worker.submit(REQUEST, late)
    gate.open.set()
    for listener in (running, waiting[1], late):
        assert listener.result() is None
    assert waiting[0].rounds == []


def test_running_job_stops_after_its_round(gate: Gate, worker: w.Worker) -> None:
    listener = Listener()
    job = worker.submit(REQUEST, listener)
    assert gate.entered.wait(WAIT)
    worker.cancel(job)
    gate.open.set()
    assert isinstance(listener.result(), w.Cancelled)
    assert len(listener.rounds) == 1
    worker.cancel(job)  # Too late, and harmless.
    after = Listener()
    worker.submit(REQUEST, after)
    assert after.result() is None
    assert after.tokens == reference_greedy(ToyModel(), PROMPT, 40)


def test_deadline(gate: Gate, worker: w.Worker) -> None:
    gate.open.set()
    listener = Listener()
    worker.submit(replace(REQUEST, timeout_s=0.0), listener)
    assert isinstance(listener.result(), w.DeadlineExceeded)


def test_failures_are_reported_and_make_the_worker_unhealthy(gate: Gate, worker: w.Worker) -> None:
    gate.open.set()
    gate.fail = RuntimeError("CUDA error")

    def run() -> Listener:
        listener = Listener()
        worker.submit(REQUEST, listener)
        listener.result()
        return listener

    for _ in range(w.Worker.MAX_FAILURES - 1):
        assert run().finished[0].error is gate.fail
    assert worker.healthy
    failure, gate.fail = gate.fail, None
    assert run().tokens == reference_greedy(ToyModel(), PROMPT, 40), "recovers, and resets"
    gate.fail = failure
    for _ in range(w.Worker.MAX_FAILURES):
        run()
    assert not worker.healthy and not worker.accepting


def test_bad_request_is_not_a_failure(gate: Gate, worker: w.Worker) -> None:
    gate.open.set()
    for _ in range(w.Worker.MAX_FAILURES):
        listener = Listener()
        worker.submit(replace(REQUEST, prompt=[999]), listener)
        assert isinstance(listener.result(), ValueError)
    assert worker.healthy


def test_broken_listener_does_not_stop_the_worker(gate: Gate, worker: w.Worker) -> None:
    def broken(event: w.Event) -> None:
        raise RuntimeError("the event loop is closed")

    gate.open.set()
    worker.submit(REQUEST, broken)
    listener = Listener()
    worker.submit(REQUEST, listener)
    assert listener.result() is None


def test_close_finishes_accepted_work(gate: Gate, worker: w.Worker) -> None:
    listeners = [Listener(), Listener()]
    for listener in listeners:
        worker.submit(REQUEST, listener)
    gate.open.set()
    worker.close(WAIT)
    assert [listener.result() for listener in listeners] == [None, None]
    assert not worker.accepting
    with pytest.raises(w.Closed):
        worker.submit(REQUEST, Listener())


def test_close_cancels_what_does_not_finish_in_time(gate: Gate, worker: w.Worker) -> None:
    running, waiting = Listener(), Listener()
    worker.submit(REQUEST, running)
    assert gate.entered.wait(WAIT)
    worker.submit(REQUEST, waiting)
    threading.Timer(0.3, gate.open.set).start()
    worker.close(0.1)
    assert isinstance(waiting.result(), w.Cancelled)
    assert isinstance(running.result(), w.Cancelled)
