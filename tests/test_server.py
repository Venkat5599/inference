"""The HTTP API over a toy model."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Sequence
from typing import Any

import pytest
from fastapi.testclient import TestClient

from specdec.drafters import ModelDrafter
from specdec.engine import SpeculativeEngine
from specdec.policy import FixedK
from specdec.serving.app import Settings, create_app
from specdec.serving.worker import Worker
from toy import ToyModel, reference_greedy

VOCAB = 128
CHAT = "/v1/chat/completions"
HELLO = {"messages": [{"role": "user", "content": "hello"}], "temperature": 0}


class AsciiCodec:
    def encode_chat(self, messages: list[dict[str, str]]) -> list[int]:
        return [ord(c) % VOCAB for m in messages for c in m["content"]]

    def decode(self, tokens: Sequence[int]) -> str:
        return "".join(chr(0x100 + t) for t in tokens)


EXPECTED = AsciiCodec().decode(reference_greedy(ToyModel(VOCAB), [ord(c) for c in "hello"], 30))


class Slow(ToyModel):
    """Runs freely until a test takes hold of it."""

    def __init__(self) -> None:
        super().__init__(VOCAB)
        self.go = threading.Event()
        self.go.set()
        self.entered = threading.Event()

    def forward(self, ids, keep):  # type: ignore[no-untyped-def]
        self.entered.set()
        assert self.go.wait(20)
        return super().forward(ids, keep)


def make_client(model: ToyModel, **settings: Any) -> TestClient:
    engines = {
        "none": SpeculativeEngine(model, reuse_prefix=True),
        "model": SpeculativeEngine(
            model, ModelDrafter(ToyModel(VOCAB, drift=0.5)), FixedK(4), reuse_prefix=True
        ),
    }
    options: dict[str, Any] = {"default_max_tokens": 30, **settings}
    config = Settings(model="toy", max_length=200, default_mode="model", **options)
    return TestClient(create_app(Worker(engines, max_queue=1), AsciiCodec(), config))


@pytest.fixture
def model() -> Slow:
    return Slow()


@pytest.fixture
def client(model: Slow) -> Iterator[TestClient]:
    with make_client(model) as client:
        yield client
        model.go.set()


def read_events(body: str) -> list[dict[str, Any]]:
    lines = [line.removeprefix("data: ") for line in body.split("\n\n") if line]
    assert lines[-1] == "[DONE]"
    return [json.loads(line) for line in lines[:-1]]


@pytest.mark.parametrize("mode", ["none", "model"])
def test_completion(client: TestClient, mode: str) -> None:
    reply = client.post(CHAT, json={**HELLO, "speculation": mode}).json()
    assert reply["choices"][0]["message"]["content"] == EXPECTED
    assert reply["choices"][0]["finish_reason"] == "length"
    assert reply["usage"]["prompt_tokens"] == 5
    assert reply["usage"]["completion_tokens"] == 30
    accepted = reply["usage"]["completion_tokens_details"]["accepted_prediction_tokens"]
    assert (accepted > 0) == (mode == "model")


def test_stream_says_the_same_as_the_plain_reply(client: TestClient) -> None:
    body = {**HELLO, "stream": True, "stream_options": {"include_usage": True}, "trace": True}
    response = client.post(CHAT, json=body)
    assert response.headers["content-type"].startswith("text/event-stream")
    *chunks, last = read_events(response.text)
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == EXPECTED
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    assert last["choices"] == [] and last["usage"]["completion_tokens"] == 30
    rounds = [c["specdec"] for c in chunks if "specdec" in c]
    assert sum(r["tokens"] for r in rounds) == 30
    assert "".join(r["drafted_text"] + r["target_text"] for r in rounds) == EXPECTED
    assert all(len(r["drafted_text"]) == r["accepted"] for r in rounds)
    assert [r["at_ms"] for r in rounds] == sorted(r["at_ms"] for r in rounds)


def test_trace_is_off_by_default(client: TestClient) -> None:
    events = read_events(client.post(CHAT, json={**HELLO, "stream": True}).text)
    assert not any("specdec" in e for e in events)


@pytest.mark.parametrize("stream", [False, True])
def test_stop_string(client: TestClient, stream: bool) -> None:
    body = {**HELLO, "stop": EXPECTED[9:12], "stream": stream}
    response = client.post(CHAT, json=body)
    if stream:
        choices = [e["choices"][0] for e in read_events(response.text)]
        text = "".join(c["delta"].get("content", "") for c in choices)
        reason = choices[-1]["finish_reason"]
    else:
        choice = response.json()["choices"][0]
        text, reason = choice["message"]["content"], choice["finish_reason"]
    assert (text, reason) == (EXPECTED[:9], "stop")


def test_end_of_reply_token(model: Slow) -> None:
    tokens = reference_greedy(ToyModel(VOCAB), [ord(c) for c in "hello"], 30)
    with make_client(model, eos_ids=frozenset({tokens[7]})) as client:
        choice = client.post(CHAT, json=HELLO).json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert len(choice["message"]["content"]) == tokens.index(tokens[7]) + 1


def test_next_turn_reuses_the_cache(client: TestClient) -> None:
    first = client.post(CHAT, json=HELLO).json()
    assert first["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    longer = {"messages": [{"role": "user", "content": "hello again"}], "temperature": 0}
    second = client.post(CHAT, json=longer).json()
    assert second["usage"]["prompt_tokens_details"]["cached_tokens"] == 5
    fresh = AsciiCodec().decode(
        reference_greedy(ToyModel(VOCAB), [ord(c) for c in "hello again"], 30)
    )
    assert second["choices"][0]["message"]["content"] == fresh


@pytest.mark.parametrize(
    ("change", "status", "word"),
    [
        ({"messages": []}, 400, "messages"),
        ({"temperature": 3}, 400, "temperature"),
        ({"tools": []}, 400, "tools"),
        ({"n": 2}, 400, "n"),
        ({"max_tokens": 0}, 400, "max_tokens"),
        ({"max_tokens": 1000}, 400, "do not fit"),
        ({"messages": [{"role": "user", "content": "x" * 300}]}, 400, "do not fit"),
        ({"messages": [{"role": "user", "content": "x" * 10**5}]}, 400, "too long"),
        ({"messages": [{"role": "user", "content": ""}]}, 400, "at least one token"),
        ({"model": "gpt"}, 404, "not served"),
        ({"speculation": "magic"}, 400, "speculation must be one of"),
    ],
)
def test_bad_requests_say_what_is_wrong(
    client: TestClient, change: dict[str, Any], status: int, word: str
) -> None:
    response = client.post(CHAT, json={**HELLO, **change})
    assert response.status_code == status
    assert word in response.json()["error"]["message"]


def test_overload_answers_429(client: TestClient, model: Slow) -> None:
    model.go.clear()
    codes: list[int] = []
    threads = [
        threading.Thread(target=lambda: codes.append(client.post(CHAT, json=HELLO).status_code))
        for _ in range(2)
    ]
    threads[0].start()
    assert model.entered.wait(20)
    threads[1].start()
    while "specdec_queue_depth 1.0" not in client.get("/metrics").text:
        pass
    refused = client.post(CHAT, json=HELLO)
    assert refused.status_code == 429
    assert refused.headers["retry-after"] == "1"
    model.go.set()
    for thread in threads:
        thread.join(20)
    assert codes == [200, 200]


def test_deadline_answers_504(model: Slow) -> None:
    model.go.clear()
    with make_client(model, timeout_s=0.1, grace_s=0.1) as client:
        assert client.post(CHAT, json=HELLO).status_code == 504
        model.go.set()


def test_internal_errors_do_not_leak(
    client: TestClient, model: Slow, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: Any) -> None:
        raise RuntimeError("secret path")

    monkeypatch.setattr(model, "forward", broken)
    response = client.post(CHAT, json=HELLO)
    assert response.status_code == 500
    assert "secret" not in response.text
    events = read_events(client.post(CHAT, json={**HELLO, "stream": True}).text)
    assert events[-1]["error"]["code"] == 500
    assert client.get("/healthz").status_code == 200
    client.post(CHAT, json=HELLO)
    assert client.get("/healthz").status_code == 503
    assert client.get("/readyz").status_code == 503


def test_api_key(model: Slow) -> None:
    with make_client(model, api_key="s3cret") as client:
        assert client.post(CHAT, json=HELLO).status_code == 401
        assert client.get("/v1/models", headers={"Authorization": "Bearer no"}).status_code == 401
        good = {"Authorization": "Bearer s3cret"}
        assert client.post(CHAT, json=HELLO, headers=good).status_code == 200
        assert client.get("/healthz").status_code == 200
        assert client.get("/").status_code == 404


def test_metrics_and_model_list(client: TestClient) -> None:
    client.post(CHAT, json=HELLO)
    text = client.get("/metrics").text
    assert 'specdec_requests_total{mode="model",outcome="ok"} 1.0' in text
    assert 'specdec_generated_tokens_total{mode="model"} 30.0' in text
    assert "specdec_first_token_seconds_count 1.0" in text
    listed = client.get("/v1/models").json()["data"][0]
    assert listed["id"] == "toy"
    assert listed["speculation"] == {"default": "model", "modes": ["none", "model"]}
    assert client.get("/").status_code == 200
