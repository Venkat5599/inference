"""Greedy exactness, cache accounting and stopping rules."""

from __future__ import annotations

import pytest
import torch

from specdec.drafters import Drafter, HybridDrafter, ModelDrafter, NgramDrafter
from specdec.engine import RequestStats, SpeculativeEngine
from specdec.policy import AdaptiveK, DraftPolicy, FixedK
from specdec.sampling import Draft, SamplingParams
from toy import CorruptRollback, ToyModel, reference_greedy

PROMPT = [3, 1, 4, 1, 5]
N = 60


def model_drafter(drift: float, vocab: int = 16) -> ModelDrafter:
    return ModelDrafter(ToyModel(vocab=vocab, drift=drift))


@pytest.mark.parametrize("k", [0, 1, 2, 4, 8])
@pytest.mark.parametrize("drift", [0.0, 0.5, 100.0], ids=["perfect", "noisy", "useless"])
def test_greedy_matches_reference_with_model_drafter(k: int, drift: float) -> None:
    engine = SpeculativeEngine(ToyModel(), model_drafter(drift), FixedK(k))
    result = engine.generate(PROMPT, N)
    assert result.tokens == reference_greedy(ToyModel(), PROMPT, N)


def test_noisy_drafter_is_partly_accepted() -> None:
    """Guards the test above: it must exercise both acceptance and rejection."""
    stats = SpeculativeEngine(ToyModel(), model_drafter(0.5), FixedK(4)).generate(PROMPT, N).stats
    assert 0.2 < stats.token_acceptance < 0.95


@pytest.mark.parametrize("k", [1, 4, 8])
def test_greedy_matches_reference_with_ngram_drafter(k: int) -> None:
    # A vocabulary of 3 repeats itself often enough for lookups to hit.
    target = ToyModel(vocab=3)
    engine = SpeculativeEngine(target, NgramDrafter(target.device), FixedK(k))
    result = engine.generate([0, 1, 2, 0, 1], N)
    assert result.tokens == reference_greedy(ToyModel(vocab=3), [0, 1, 2, 0, 1], N)
    assert 0 < result.stats.accepted < result.stats.drafted


@pytest.mark.parametrize("drift", [0.0, 0.5, 100.0])
def test_greedy_matches_reference_with_adaptive_k(drift: float) -> None:
    policy = AdaptiveK(cost_ratio=0.3, probe_every=3)
    result = SpeculativeEngine(ToyModel(), model_drafter(drift), policy).generate(PROMPT, N)
    assert result.tokens == reference_greedy(ToyModel(), PROMPT, N)


@pytest.mark.parametrize("position", range(len(PROMPT)))
def test_toy_model_depends_on_every_cached_token(position: int) -> None:
    changed = list(PROMPT)
    changed[position] += 1
    assert not torch.equal(ToyModel().logits_for(PROMPT), ToyModel().logits_for(changed))


def test_exactness_check_catches_a_corrupt_rollback() -> None:
    engine = SpeculativeEngine(CorruptRollback(), model_drafter(0.5), FixedK(4))
    assert engine.generate(PROMPT, N).tokens != reference_greedy(ToyModel(), PROMPT, N)


def test_caches_hold_exactly_the_committed_tokens() -> None:
    target, draft = ToyModel(), ToyModel(drift=0.5)
    engine = SpeculativeEngine(target, ModelDrafter(draft), FixedK(4))
    tokens = list(PROMPT)
    for chunk in engine.stream(PROMPT, N):
        tokens.extend(chunk)
        assert target.cache == tokens[:-1]
        assert draft.cache == tokens[: len(draft.cache)]


@pytest.mark.parametrize("budget", [1, 2, 3, 7])
def test_budget_is_met_exactly(budget: int) -> None:
    engine = SpeculativeEngine(ToyModel(), model_drafter(0.0), FixedK(4))
    result = engine.generate(PROMPT, budget)
    assert result.tokens == reference_greedy(ToyModel(), PROMPT, budget)
    assert result.stats.new_tokens == budget


@pytest.mark.parametrize("stop_at", range(8))
def test_stops_at_eos_anywhere_in_a_draft(stop_at: int) -> None:
    expected = reference_greedy(ToyModel(vocab=1000), PROMPT, 20)
    assert len(set(expected[:8])) == 8
    engine = SpeculativeEngine(ToyModel(vocab=1000), model_drafter(0.0, vocab=1000), FixedK(4))
    result = engine.generate(PROMPT, 20, eos_ids=frozenset({expected[stop_at]}))
    assert result.tokens == expected[: stop_at + 1]


def drafters() -> list[Drafter]:
    return [model_drafter(0.5, vocab=3), NgramDrafter(torch.device("cpu"))]


@pytest.mark.parametrize("drafter", drafters(), ids=lambda d: d.name)
def test_requests_do_not_affect_each_other(drafter: Drafter) -> None:
    prompt = [0, 1, 2, 0, 1]
    engine = SpeculativeEngine(ToyModel(vocab=3), drafter, FixedK(4))
    first = engine.generate(prompt, N)
    engine.generate([2, 2, 1, 1, 0, 0] * 20, N)
    again = engine.generate(prompt, N)
    assert again.tokens == first.tokens
    assert again.stats.accepted_per_round == first.stats.accepted_per_round


def test_ngram_drafter_copies_the_latest_continuation() -> None:
    drafter = NgramDrafter(torch.device("cpu"), max_ngram=2)

    def propose(tokens: list[int], k: int) -> list[int]:
        draft: Draft = drafter.propose(tokens, k, SamplingParams(), None)
        return draft.ids.tolist()

    assert propose([1, 2, 7, 1, 2, 8, 9, 1, 2], 2) == [8, 9]
    drafter.rollback(0)
    assert propose([1, 2], 2) == [], "nothing may survive from the last request"


def test_seed_makes_sampling_reproducible() -> None:
    engine = SpeculativeEngine(ToyModel(), model_drafter(0.5))
    params = SamplingParams(temperature=1.0)
    runs = [engine.generate(PROMPT, N, params, seed=s).tokens for s in (1, 1, 2)]
    assert runs[0] == runs[1] != runs[2]


def test_stats_add_up() -> None:
    stats = RequestStats()
    engine = SpeculativeEngine(ToyModel(), model_drafter(0.5), FixedK(4))
    chunks = list(engine.stream(PROMPT, N, stats=stats))
    assert stats.new_tokens == sum(map(len, chunks)) == N
    assert stats.rounds == len(chunks) == len(stats.accepted_per_round)
    assert stats.accepted + stats.rounds == N
    assert stats.accepted <= stats.judged <= stats.drafted
    assert 0 < stats.ttft_s <= stats.total_s


@pytest.mark.parametrize(("prompt", "budget"), [([], 1), ([1], 0)])
def test_rejects_bad_requests(prompt: list[int], budget: int) -> None:
    with pytest.raises(ValueError):
        SpeculativeEngine(ToyModel()).generate(prompt, budget)


def feed(policy: DraftPolicy, acceptance: int, rounds: int) -> list[int]:
    ks = []
    for _ in range(rounds):
        k = policy.next_k()
        policy.update(k, k * acceptance)
        ks.append(k)
    return ks


def test_adaptive_k_turns_drafting_off_and_back_on() -> None:
    policy = AdaptiveK(cost_ratio=0.3, max_k=8, probe_every=4)
    assert policy.next_k() > 0
    ks = feed(policy, acceptance=0, rounds=80)
    assert set(ks[-20:]) == {0, 1}, "should only probe"
    assert ks[-20:].count(1) == 5
    ks = feed(policy, acceptance=1, rounds=200)
    assert ks[-1] == 8


def make_hybrid(drift: float, vocab: int) -> HybridDrafter:
    return HybridDrafter(
        NgramDrafter(torch.device("cpu")),
        model_drafter(drift, vocab),
        AdaptiveK(0.02, probe_every=4),
        AdaptiveK(0.4, probe_every=4),
    )


@pytest.mark.parametrize("vocab", [3, 16])
@pytest.mark.parametrize("drift", [0.0, 0.5, 100.0])
def test_greedy_matches_reference_with_hybrid_drafter(drift: float, vocab: int) -> None:
    hybrid = make_hybrid(drift, vocab)
    prompt = [t % vocab for t in PROMPT]
    result = SpeculativeEngine(ToyModel(vocab=vocab), hybrid, hybrid).generate(prompt, 120)
    assert result.tokens == reference_greedy(ToyModel(vocab=vocab), prompt, 120)


def test_hybrid_uses_the_source_that_pays() -> None:
    hybrid = make_hybrid(0.0, 16)
    # Every token repeats, so there is always something to copy.
    tokens = [1, 2, 3] * 10
    used = []
    for _ in range(40):
        draft = hybrid.propose(tokens, 8, SamplingParams(), None)
        copied = hybrid._used is hybrid.copy_policy
        hybrid.model.rollback(len(tokens) - 1)
        hybrid.update(len(draft), 0 if copied else len(draft))
        used.append("copy" if copied else "model")
    assert used[0] == "copy"
    assert used[-20:].count("copy") == 5, "only probes, one round in four"


def test_hybrid_checks_the_vocabulary() -> None:
    hybrid = make_hybrid(0.0, 3)
    with pytest.raises(ValueError, match="vocabular"):
        SpeculativeEngine(ToyModel(vocab=16), hybrid, hybrid)


@pytest.mark.parametrize("kind", ["none", "model", "ngram", "hybrid"])
def test_reused_prefix_changes_nothing_but_the_work(kind: str) -> None:
    vocab = 3
    target = ToyModel(vocab=vocab)
    hybrid = make_hybrid(0.5, vocab)
    drafter: Drafter | None = {
        "none": None,
        "model": model_drafter(0.5, vocab),
        "ngram": NgramDrafter(target.device),
        "hybrid": hybrid,
    }[kind]
    policy = hybrid if kind == "hybrid" else FixedK(4 if drafter else 0)
    engine = SpeculativeEngine(target, drafter, policy, reuse_prefix=True)
    prompt = [0, 1, 2, 0, 1]
    first = engine.generate(prompt, 20)
    turns = [
        ([*prompt, *first.tokens, 2, 1], len(prompt) + 19),  # The next turn.
        ([*prompt, *first.tokens, 2, 1], len(prompt) + 21),  # The same request again.
        ([*prompt, 1 - first.tokens[0] % 2, 2], None),  # An edited turn.
        ([2, 2], None),
        ([0], 0),
    ]
    for turn, cached in turns:
        result = engine.generate(turn, 20)
        assert result.tokens == reference_greedy(ToyModel(vocab=vocab), turn, 20)
        if cached is not None:
            assert result.stats.cached_tokens == cached


def test_prefix_is_not_reused_after_a_stop_or_a_failure() -> None:
    target = ToyModel(vocab=1000)
    engine = SpeculativeEngine(target, model_drafter(0.0, vocab=1000), FixedK(4), reuse_prefix=True)
    expected = reference_greedy(ToyModel(vocab=1000), PROMPT, 20)
    # The draft ran past this token, so the cache held tokens that were never returned.
    stopped = engine.generate(PROMPT, 20, eos_ids=frozenset({expected[1]}))
    assert target.cache == [*PROMPT, *stopped.tokens][: target.length]
    turn = [*PROMPT, *expected[:2], 7, 8, 9]
    assert engine.generate(turn, 20).tokens == reference_greedy(ToyModel(vocab=1000), turn, 20)

    forward = target.forward

    def broken(ids: torch.Tensor, keep: int) -> torch.Tensor:
        forward(ids, keep)
        raise RuntimeError

    target.forward = broken  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        engine.generate(turn, 5)
    target.forward = forward  # type: ignore[method-assign]
    result = engine.generate(turn, 20)
    assert result.stats.cached_tokens == 0
    assert result.tokens == reference_greedy(ToyModel(vocab=1000), turn, 20)


@pytest.mark.parametrize("token", [-1, 16])
def test_rejects_tokens_outside_the_vocabulary(token: int) -> None:
    with pytest.raises(ValueError, match="token ids"):
        SpeculativeEngine(ToyModel()).generate([1, token], 1)
