"""Exactness with the real models. Run with ``pytest -m gpu``.

float32 on purpose: in half precision a one-token and a several-token forward pass round
differently, which can flip the argmax when two tokens are nearly tied. The benchmark reports how
often that happens.
"""

from __future__ import annotations

import gc
from collections.abc import Iterator

import pytest
import torch
from transformers import AutoTokenizer

from specdec.drafters import HybridDrafter, ModelDrafter, NgramDrafter
from specdec.engine import SpeculativeEngine
from specdec.hf import HFModel
from specdec.policy import AdaptiveK, FixedK
from specdec.sampling import Draft, SamplingParams, verify

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]

DRAFT = "Qwen/Qwen2.5-0.5B-Instruct"
BIG = "Qwen/Qwen2.5-1.5B-Instruct"
NEW = 100
QUESTION = "Write a Python function that merges two sorted lists, then explain it."


@pytest.fixture(scope="module")
def prompt() -> list[int]:
    ids: list[int] = AutoTokenizer.from_pretrained(BIG).apply_chat_template(
        [{"role": "user", "content": QUESTION}], add_generation_prompt=True, return_dict=False
    )
    return ids


@pytest.fixture(scope="module", params=[0, 9], ids=["eager", "graphs"])
def target(request: pytest.FixtureRequest) -> Iterator[HFModel]:
    model = HFModel.load(BIG, dtype=torch.float32, max_length=256, graph_tokens=request.param)
    yield model
    del model
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def draft() -> HFModel:
    return HFModel.load(DRAFT, dtype=torch.float16, max_length=256, graph_tokens=2)


@pytest.fixture(scope="module")
def expected(target: HFModel, prompt: list[int]) -> list[int]:
    ids = torch.tensor([prompt], device="cuda")
    output = target._model.generate(  # type: ignore[operator]
        ids, max_new_tokens=NEW, do_sample=False, repetition_penalty=1.0
    )
    tokens: list[int] = output[0, len(prompt) :].tolist()
    assert len(tokens) == NEW
    return tokens


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_verify_does_not_read_back_the_acceptance_count(temperature: float) -> None:
    # Look for the host-side item() that scalar CUDA indexing triggers. Account for
    # PyTorch versions where multinomial itself performs scalar reads.
    params = SamplingParams(temperature=temperature)
    logits = torch.eye(4, device="cuda")
    draft = Draft(torch.tensor([0, 1, 3], device="cuda"))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        verify(logits, draft, params)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as baseline:
        if not params.greedy:
            torch.multinomial(torch.ones(4, device="cuda"), 1)

    def reads(profile: torch.profiler.profile) -> int:
        return sum(event.count for event in profile.key_averages() if event.key == "aten::item")

    assert reads(trace) == reads(baseline)


def test_plain_decoding_matches_transformers(
    target: HFModel, prompt: list[int], expected: list[int]
) -> None:
    assert SpeculativeEngine(target).generate(prompt, NEW).tokens == expected


@pytest.mark.parametrize("k", [2, 4, 8])
def test_model_drafter_is_exact(
    target: HFModel, draft: HFModel, prompt: list[int], expected: list[int], k: int
) -> None:
    result = SpeculativeEngine(target, ModelDrafter(draft), FixedK(k)).generate(prompt, NEW)
    assert result.tokens == expected
    assert result.stats.accepted > 0


def test_ngram_drafter_is_exact(target: HFModel, prompt: list[int], expected: list[int]) -> None:
    result = SpeculativeEngine(target, NgramDrafter(target.device), FixedK(8)).generate(prompt, NEW)
    assert result.tokens == expected
    assert result.stats.accepted > 0


def test_hybrid_drafter_is_exact(
    target: HFModel, draft: HFModel, prompt: list[int], expected: list[int]
) -> None:
    hybrid = HybridDrafter(
        NgramDrafter(target.device), ModelDrafter(draft), AdaptiveK(0.02), AdaptiveK(0.45)
    )
    result = SpeculativeEngine(target, hybrid, hybrid).generate(prompt, NEW)
    assert result.tokens == expected
    assert result.stats.accepted > 0


def test_reused_prefix_is_exact(
    target: HFModel, draft: HFModel, prompt: list[int], expected: list[int]
) -> None:
    engine = SpeculativeEngine(target, ModelDrafter(draft), FixedK(4), reuse_prefix=True)
    engine.generate([*prompt[:-3], 1, 2, 3], 20)
    result = engine.generate(prompt, NEW)
    assert result.stats.cached_tokens == len(prompt) - 3
    assert result.tokens == expected
