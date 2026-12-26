"""The Hugging Face backend, checked on a tiny random Qwen2 (no downloads)."""

from __future__ import annotations

import pytest
import torch
from transformers import PreTrainedModel, Qwen2Config, Qwen2ForCausalLM

from specdec.drafters import ModelDrafter, NgramDrafter
from specdec.engine import SpeculativeEngine
from specdec.hf import HFModel
from specdec.policy import FixedK

PROMPT = [5, 17, 3, 42, 8, 5, 17]


def tiny(seed: int = 0, vocab: int = 64) -> PreTrainedModel:
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        eos_token_id=None,
        bos_token_id=None,
        pad_token_id=None,
    )
    return Qwen2ForCausalLM(config).eval()


def close(a: torch.Tensor, b: torch.Tensor) -> None:
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


@torch.no_grad()
def test_logits_match_a_plain_forward_pass() -> None:
    raw = tiny()
    full = raw(torch.tensor([PROMPT]), use_cache=False).logits[0]
    model = HFModel(raw, max_length=32)
    steps = [
        model.forward(torch.tensor(PROMPT[:3]), keep=3),  # prefill
        model.forward(torch.tensor(PROMPT[3:4]), keep=1),  # one token
        model.forward(torch.tensor(PROMPT[4:]), keep=3),  # several tokens on a warm cache
    ]
    close(torch.cat(steps), full)


@torch.no_grad()
def test_rollback_equals_a_fresh_cache() -> None:
    raw = tiny()
    model = HFModel(raw, max_length=32)
    model.forward(torch.tensor([*PROMPT[:4], 60, 61, 62]), keep=1)
    model.rollback(4)
    assert model.length == 4
    resumed = model.forward(torch.tensor(PROMPT[4:]), keep=3)
    close(resumed, raw(torch.tensor([PROMPT]), use_cache=False).logits[0, -3:])


def test_cache_never_reallocates() -> None:
    model = HFModel(tiny(), max_length=32)
    model.forward(torch.tensor(PROMPT), keep=1)
    layer = model._layers[0]
    before = layer.keys.data_ptr(), layer.values.data_ptr()
    model.rollback(2)
    model.forward(torch.tensor(PROMPT), keep=1)
    assert (layer.keys.data_ptr(), layer.values.data_ptr()) == before


def test_overflow_and_bad_rollback_raise() -> None:
    model = HFModel(tiny(), max_length=8)
    model.forward(torch.tensor(PROMPT), keep=1)
    with pytest.raises(ValueError, match="exceeds max_length=8"):
        model.forward(torch.tensor([1, 2]), keep=1)
    assert model.length == len(PROMPT)
    with pytest.raises(ValueError, match="cannot roll back"):
        model.rollback(len(PROMPT) + 1)


def test_filling_the_cache_to_the_last_slot_works() -> None:
    # The final token is returned but never cached, hence the + 1.
    budget = 16 - len(PROMPT) + 1
    engine = SpeculativeEngine(HFModel(tiny(), 16), ModelDrafter(HFModel(tiny(1), 16)), FixedK(4))
    assert len(engine.generate(PROMPT, budget).tokens) == budget


@pytest.mark.parametrize("k", [0, 1, 4, 8])
@pytest.mark.parametrize("drafter", ["self", "other", "ngram"])
def test_engine_matches_transformers_generate(k: int, drafter: str) -> None:
    raw = tiny()
    expected = raw.generate(torch.tensor([PROMPT]), max_new_tokens=60, do_sample=False)
    target = HFModel(raw, max_length=128)
    source = {
        "self": lambda: ModelDrafter(HFModel(raw, max_length=128)),
        "other": lambda: ModelDrafter(HFModel(tiny(1), max_length=128)),
        "ngram": lambda: NgramDrafter(target.device),
    }[drafter]()
    result = SpeculativeEngine(target, source, FixedK(k)).generate(PROMPT, 60)
    assert result.tokens == expected[0, len(PROMPT) :].tolist()


def test_vocabularies_must_match() -> None:
    drafter = ModelDrafter(HFModel(tiny(vocab=32), 32))
    with pytest.raises(ValueError, match="vocabular"):
        SpeculativeEngine(HFModel(tiny(), 32), drafter)


@torch.inference_mode()
def test_fixed_shape_forward_matches_the_normal_one() -> None:
    """This is the pass that CUDA graphs record; it also works without a GPU."""
    raw = tiny()
    model = HFModel(raw, max_length=32)
    # Leave stale entries behind: the mask must hide them.
    model.forward(torch.tensor([*PROMPT[:4], 60, 61, 62]), keep=1)
    logits = model._fixed_shape_forward(torch.tensor(PROMPT[4:]), torch.tensor(4))
    close(logits, raw(torch.tensor([PROMPT]), use_cache=False).logits[0, 4:])


def test_graphs_need_a_gpu() -> None:
    with pytest.raises(ValueError, match="need a CUDA device"):
        HFModel(tiny(), max_length=32, graph_tokens=2)
