"""Tiny deterministic language models, so exactness can be tested without weights."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

import torch


@cache
def _noise(seed: int, prefix: tuple[int, ...], vocab: int) -> torch.Tensor:
    # Seeded by the whole prefix: one wrong token anywhere in the cache changes the logits.
    generator = torch.Generator().manual_seed(hash((seed, *prefix)) % 2**63)
    return torch.randn(vocab, generator=generator)


class ToyModel:
    """Its logits are a pseudo-random function of every token in the cache.

    ``drift`` mixes in a second function, which gives a draft model that agrees with the
    target only some of the time.
    """

    def __init__(self, vocab: int = 16, seed: int = 0, drift: float = 0.0) -> None:
        self.vocab_size = vocab
        self.device = torch.device("cpu")
        self.cache: list[int] = []
        self.seed = seed
        self.drift = drift

    @property
    def length(self) -> int:
        return len(self.cache)

    def logits_for(self, prefix: Sequence[int]) -> torch.Tensor:
        key = tuple(prefix)
        own = _noise(self.seed, key, self.vocab_size)
        if not self.drift:
            return own
        return own + self.drift * _noise(self.seed + 1, key, self.vocab_size)

    def forward(self, ids: torch.Tensor, keep: int) -> torch.Tensor:
        assert ids.ndim == 1
        assert 1 <= keep <= len(ids)
        self.cache.extend(ids.tolist())
        end = len(self.cache)
        return torch.stack(
            [self.logits_for(self.cache[:i]) for i in range(end - keep + 1, end + 1)]
        )

    def rollback(self, length: int) -> None:
        assert 0 <= length <= len(self.cache)
        del self.cache[length:]


class CorruptRollback(ToyModel):
    """Has the right cache length after a rollback, but the wrong contents."""

    def rollback(self, length: int) -> None:
        self.cache = self.cache[len(self.cache) - length :]


def reference_greedy(model: ToyModel, prompt: Sequence[int], n: int) -> list[int]:
    """Greedy decoding written without any engine code."""
    tokens = list(prompt)
    for _ in range(n):
        tokens.append(int(model.logits_for(tokens).argmax()))
    return tokens[len(prompt) :]
