"""Token selection and the speculative verification rule.

Everything here is a pure function of tensors, so the correctness argument can be
tested without a model.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class SamplingParams:
    """How tokens are picked. ``temperature == 0`` means greedy."""

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0 (0 disables it)")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0


@dataclass(frozen=True)
class Draft:
    """Proposed tokens.

    ``probs[i]`` is the distribution ``ids[i]`` was sampled from. ``None`` means the
    proposal was deterministic, i.e. all the mass was on ``ids[i]``.
    """

    ids: Tensor
    probs: Tensor | None = None

    def __len__(self) -> int:
        return int(self.ids.shape[0])


@dataclass(frozen=True)
class Verdict:
    """Result of one verification: the kept draft tokens plus one target token."""

    accepted: int
    tokens: list[int]


def to_probs(logits: Tensor, params: SamplingParams) -> Tensor:
    """Turn ``[n, vocab]`` logits into the distribution that is really sampled from."""
    if params.greedy:
        raise ValueError("greedy decoding has no sampling distribution")
    # float32: half precision rounds small tail probabilities to zero.
    scores = logits.float() / params.temperature
    if 0 < params.top_k < scores.shape[-1]:
        kth = scores.topk(params.top_k, dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores < kth, float("-inf"))
    if params.top_p < 1:
        ordered, order = scores.sort(dim=-1, descending=True)
        probs = ordered.softmax(-1)
        # Drop a token when the mass *before* it already reaches top_p, so the token
        # that crosses the threshold is kept and at least one always survives.
        drop = probs.cumsum(-1) - probs >= params.top_p
        scores = scores.masked_fill(drop.scatter(-1, order, drop), float("-inf"))
    return scores.softmax(-1)


def select(
    logits: Tensor, params: SamplingParams, generator: torch.Generator | None = None
) -> tuple[Tensor, Tensor | None]:
    """Pick one token per row. Returns ``(ids, probs)``; ``probs`` is None when greedy."""
    if params.greedy:
        return logits.argmax(-1), None
    probs = to_probs(logits, params)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1), probs


def verify(
    target_logits: Tensor,
    draft: Draft,
    params: SamplingParams,
    generator: torch.Generator | None = None,
) -> Verdict:
    """Accept a prefix of ``draft`` and add one token from the target.

    ``target_logits`` has ``len(draft) + 1`` rows: row ``i`` predicts the token at draft
    position ``i``, and the last row predicts the one after the draft.

    Greedy keeps draft tokens while they equal the target's argmax. Sampling follows
    Leviathan et al. (2023), Algorithm 1: accept ``x ~ q`` with probability
    ``min(1, p(x) / q(x))``; on the first rejection resample from ``max(p - q, 0)``,
    normalised. The emitted tokens are then distributed exactly as samples from ``p``.

    The whole decision runs on the device and is read back once, so a round costs a
    single host/device synchronisation however long the draft is.
    """
    k = len(draft)
    if target_logits.shape[0] != k + 1:
        raise ValueError(f"expected {k + 1} rows of target logits, got {target_logits.shape[0]}")

    if params.greedy:
        choice = target_logits.argmax(-1)
        accepted = (choice[:k] == draft.ids).long().cumprod(0).sum()
        # The accepted prefix already equals choice[:n]. Read it and the bonus together:
        # indexing choice with a scalar CUDA tensor would first copy that index to the CPU.
        n, *choices = torch.cat([accepted.view(1), choice]).tolist()
        return Verdict(accepted=n, tokens=choices[: n + 1])
    else:
        p = to_probs(target_logits, params)
        q = torch.zeros_like(p)  # The extra row stays zero: nothing was drafted there.
        if draft.probs is None:
            q[:k].scatter_(1, draft.ids[:, None], 1.0)
        else:
            q[:k] = draft.probs
        p_x = p[:k].gather(1, draft.ids[:, None]).squeeze(1)
        q_x = q[:k].gather(1, draft.ids[:, None]).squeeze(1)
        u = torch.rand(k, device=p.device, generator=generator)
        accepted = (u * q_x < p_x).long().cumprod(0).sum()
        if p.device.type == "cpu":
            # On CPU these are cheap views; index_select copies two vocabulary-sized rows.
            i = int(accepted)
            target, proposal = p[i], q[i]
        else:
            row = accepted.view(1)
            target = p.index_select(0, row).squeeze(0)
            proposal = q.index_select(0, row).squeeze(0)
        residual = (target - proposal).clamp_min(0)
        # p == q leaves no residual. A rejection there can only come from rounding.
        residual = torch.where(residual.sum() > 0, residual, target)
        bonus = torch.multinomial(residual, 1, generator=generator).squeeze(0)

    n, last, *ids = torch.cat([accepted.view(1), bonus.view(1), draft.ids]).tolist()
    return Verdict(accepted=n, tokens=[*ids[:n], last])
