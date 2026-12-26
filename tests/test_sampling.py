"""The verification rule must emit tokens distributed exactly as the target's samples."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from itertools import product

import pytest
import torch
from scipy.stats import chisquare

import specdec.engine
from specdec.drafters import Drafter, ModelDrafter
from specdec.engine import SpeculativeEngine
from specdec.policy import FixedK
from specdec.sampling import Draft, SamplingParams, Verdict, to_probs, verify
from toy import ToyModel

VOCAB, LENGTH, SAMPLES = 3, 4, 8000
PROMPT = [0, 1, 2]


class ConstantDrafter:
    """Always proposes the same token: a deterministic draft with no probabilities."""

    name = "constant"

    def propose(
        self, tokens: object, k: int, params: SamplingParams, generator: torch.Generator | None
    ) -> Draft:
        return Draft(torch.ones(k, dtype=torch.long))

    def rollback(self, length: int) -> None:
        pass


def exact_distribution(params: SamplingParams) -> dict[tuple[int, ...], float]:
    """Probability of every possible output, computed from the target alone."""
    target = ToyModel(vocab=VOCAB)
    result = {}
    for output in product(range(VOCAB), repeat=LENGTH):
        prob, prefix = 1.0, list(PROMPT)
        for token in output:
            prob *= float(to_probs(target.logits_for(prefix)[None].double(), params)[0, token])
            prefix.append(token)
        result[output] = prob
    return result


def p_value(drafter: Drafter, params: SamplingParams) -> float:
    torch.manual_seed(0)
    engine = SpeculativeEngine(ToyModel(vocab=VOCAB), drafter, FixedK(3))
    counts = Counter(tuple(engine.generate(PROMPT, LENGTH, params).tokens) for _ in range(SAMPLES))
    expected = exact_distribution(params)
    assert all(expected[output] > 0 for output in counts), "sampled an impossible output"
    # Pool rare outputs: the chi-square approximation needs about 5 expected per cell.
    cells = [(counts[o], p * SAMPLES) for o, p in expected.items() if p * SAMPLES >= 5]
    rest = [(counts[o], p * SAMPLES) for o, p in expected.items() if 0 < p * SAMPLES < 5]
    if rest:
        cells.append((sum(c for c, _ in rest), sum(e for _, e in rest)))
    observed, wanted = zip(*cells, strict=True)
    scale = sum(observed) / sum(wanted)
    return float(chisquare(observed, [w * scale for w in wanted]).pvalue)


@pytest.mark.parametrize(
    "params",
    [
        SamplingParams(temperature=1.0),
        SamplingParams(temperature=0.7, top_p=0.9),
        SamplingParams(temperature=1.3, top_k=2),
    ],
    ids=["plain", "top_p", "top_k"],
)
@pytest.mark.parametrize(
    "make_drafter",
    [lambda: ModelDrafter(ToyModel(vocab=VOCAB, drift=1.0)), ConstantDrafter],
    ids=["model", "deterministic"],
)
def test_samples_follow_the_target(
    make_drafter: Callable[[], Drafter], params: SamplingParams
) -> None:
    assert p_value(make_drafter(), params) > 0.001


def test_statistical_check_catches_a_wrong_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resampling from ``p`` instead of ``max(p - q, 0)`` is the classic mistake."""

    def wrong(
        logits: torch.Tensor,
        draft: Draft,
        params: SamplingParams,
        generator: torch.Generator | None = None,
    ) -> Verdict:
        verdict = verify(logits, draft, params, generator)
        p = to_probs(logits, params)[verdict.accepted]
        return Verdict(verdict.accepted, [*verdict.tokens[:-1], int(torch.multinomial(p, 1))])

    monkeypatch.setattr(specdec.engine, "verify", wrong)
    drafter = ModelDrafter(ToyModel(vocab=VOCAB, drift=1.0))
    assert p_value(drafter, SamplingParams(temperature=1.0)) < 1e-6


def test_filters_keep_the_right_tokens() -> None:
    logits = torch.tensor([[0.5, 0.3, 0.15, 0.05]]).log()

    def kept(**kwargs: float) -> list[int]:
        probs = to_probs(logits, SamplingParams(temperature=1.0, **kwargs))  # type: ignore[arg-type]
        assert probs.sum().item() == pytest.approx(1)
        return probs[0].nonzero().flatten().tolist()

    assert kept() == [0, 1, 2, 3]
    assert kept(top_k=2) == [0, 1]
    assert kept(top_p=0.6) == [0, 1]
    assert kept(top_p=0.01) == [0]


def test_identical_models_accept_everything() -> None:
    logits = torch.randn(5, 50, generator=torch.Generator().manual_seed(0))
    params = SamplingParams(temperature=1.0)
    probs = to_probs(logits[:4], params)
    verdict = verify(logits, Draft(torch.multinomial(probs, 1).squeeze(1), probs), params)
    assert verdict.accepted == 4
    assert len(verdict.tokens) == 5


def test_verify_checks_the_number_of_rows() -> None:
    with pytest.raises(ValueError, match="expected 3 rows"):
        verify(torch.zeros(2, 4), Draft(torch.zeros(2, dtype=torch.long)), SamplingParams())


@pytest.mark.parametrize("bad", [{"temperature": -1}, {"top_k": -1}, {"top_p": 0}, {"top_p": 2}])
def test_params_are_validated(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        SamplingParams(**bad)  # type: ignore[arg-type]
