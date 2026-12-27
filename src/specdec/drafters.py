"""Sources of draft tokens."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import torch

from .policy import AdaptiveK
from .sampling import Draft, SamplingParams, select


class CausalModel(Protocol):
    """A language model that owns a KV cache which can be cut back."""

    @property
    def device(self) -> torch.device: ...

    @property
    def vocab_size(self) -> int: ...

    @property
    def length(self) -> int:
        """Number of tokens in the cache."""
        ...

    def forward(self, ids: torch.Tensor, keep: int) -> torch.Tensor:
        """Append 1-D ``ids`` to the cache; return logits of the last ``keep`` positions."""
        ...

    def rollback(self, length: int) -> None:
        """Forget every cached token after the first ``length``."""
        ...


class Drafter(Protocol):
    name: str

    def propose(
        self,
        tokens: Sequence[int],
        k: int,
        params: SamplingParams,
        generator: torch.Generator | None,
    ) -> Draft:
        """Propose at most ``k`` tokens to follow ``tokens``."""
        ...

    def rollback(self, length: int) -> None:
        """Only the first ``length`` tokens are still valid."""
        ...


class ModelDrafter:
    """Drafts with a smaller language model that shares the target's vocabulary."""

    name = "model"

    def __init__(self, model: CausalModel) -> None:
        self.model = model

    def propose(
        self,
        tokens: Sequence[int],
        k: int,
        params: SamplingParams,
        generator: torch.Generator | None,
    ) -> Draft:
        # Usually one token, two after a fully accepted draft, the prompt at first.
        pending = torch.tensor(tokens[self.model.length :], device=self.model.device)
        ids, probs = [], []
        for _ in range(k):
            token, prob = select(self.model.forward(pending, keep=1), params, generator)
            ids.append(token)
            if prob is not None:
                probs.append(prob)
            pending = token  # Stays on the device: no sync inside the draft loop.
        return Draft(torch.cat(ids), torch.cat(probs) if probs else None)

    def rollback(self, length: int) -> None:
        self.model.rollback(min(length, self.model.length))


class NgramDrafter:
    """Copies what followed the last occurrence of the current suffix ("prompt lookup").

    Costs no GPU time. Pays off when the output repeats its context: code edits,
    summaries, extraction.
    """

    name = "ngram"

    def __init__(self, device: torch.device, max_ngram: int = 3, min_ngram: int = 1) -> None:
        if not 1 <= min_ngram <= max_ngram:
            raise ValueError("need 1 <= min_ngram <= max_ngram")
        self._device = device
        self._sizes = range(max_ngram, min_ngram - 1, -1)
        # n-gram -> index of the token that followed its latest occurrence.
        self._index: dict[tuple[int, ...], int] = {}
        self._indexed = 0

    def propose(
        self,
        tokens: Sequence[int],
        k: int,
        params: SamplingParams,
        generator: torch.Generator | None,
    ) -> Draft:
        # Index n-grams ending before each new position. The current suffix has no
        # continuation yet, so it is not in the index and cannot match itself.
        for end in range(self._indexed, len(tokens)):
            for n in self._sizes:
                if end >= n:
                    self._index[tuple(tokens[end - n : end])] = end
        self._indexed = len(tokens)

        found: Sequence[int] = ()
        for n in self._sizes:
            start = self._index.get(tuple(tokens[-n:])) if len(tokens) >= n else None
            if start is not None:
                found = tokens[start : start + k]
                break
        return Draft(torch.tensor(list(found), dtype=torch.long, device=self._device))

    def rollback(self, length: int) -> None:
        # propose() only sees committed tokens, so within a request nothing is ever undone.
        # A shorter length means that a new request has started.
        if length < self._indexed:
            self._index.clear()
            self._indexed = 0


class HybridDrafter:
    """Copies when copying pays, and asks the draft model otherwise.

    Also acts as the engine's draft policy, because the best draft length depends on which
    source is used: ``SpeculativeEngine(target, hybrid, hybrid)``. Each source has its own
    acceptance estimate, and every round goes to the one with the higher predicted speedup.
    The choice only looks at committed tokens, so sampling stays exact.

    ``copy_policy`` should have a cost ratio of 0: a lookup takes no GPU time, and the target
    reads nine tokens about as fast as three.
    """

    name = "hybrid"

    def __init__(
        self,
        copy: NgramDrafter,
        model: ModelDrafter,
        copy_policy: AdaptiveK,
        model_policy: AdaptiveK,
    ) -> None:
        self.copy = copy
        self.model = model
        self.copy_policy = copy_policy
        self.model_policy = model_policy
        self._used = model_policy
        self._passed_over = 0

    def next_k(self) -> int:
        return max(self.copy_policy.max_k, self.model_policy.max_k)

    def update(self, drafted: int, accepted: int) -> None:
        self._used.update(drafted, accepted)

    def propose(
        self,
        tokens: Sequence[int],
        k: int,
        params: SamplingParams,
        generator: torch.Generator | None,
    ) -> Draft:
        copied = self.copy.propose(tokens, k, params, generator)
        if len(copied) and self._should_copy():
            self._used = self.copy_policy
            # At least one: a rejected copy costs almost nothing and keeps the estimate fresh.
            return Draft(copied.ids[: max(1, self.copy_policy.next_k())])
        self._used = self.model_policy
        k = min(k, self.model_policy.next_k())
        if k == 0:
            return Draft(copied.ids[:0])
        return self.model.propose(tokens, k, params, generator)

    def _should_copy(self) -> bool:
        if self.copy_policy.best()[0] >= self.model_policy.best()[0]:
            self._passed_over = 0
            return True
        self._passed_over += 1
        if self._passed_over >= self.copy_policy.probe_every:
            self._passed_over = 0
            return True
        return False

    def rollback(self, length: int) -> None:
        self.copy.rollback(length)
        self.model.rollback(length)
