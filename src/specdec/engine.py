"""The speculative decoding loop."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import torch

from .drafters import CausalModel, Drafter, HybridDrafter, ModelDrafter
from .policy import DraftPolicy, FixedK
from .sampling import Draft, SamplingParams, verify


@dataclass
class RequestStats:
    """What happened while serving one request."""

    prompt_tokens: int = 0
    cached_tokens: int = 0  # Prompt tokens that were already in the cache.
    new_tokens: int = 0
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    judged: int = 0
    ttft_s: float = 0.0
    total_s: float = 0.0
    accepted_per_round: list[int] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        """Share of drafted tokens that were kept."""
        return self.accepted / self.drafted if self.drafted else 0.0

    @property
    def token_acceptance(self) -> float:
        """Chance that a draft token is kept, given that the ones before it were.

        This is the alpha of the cost model. It ignores tokens after a rejection, which
        were thrown away without being judged.
        """
        return self.accepted / self.judged if self.judged else 0.0

    @property
    def tokens_per_round(self) -> float:
        return self.new_tokens / self.rounds if self.rounds else 0.0

    @property
    def decode_tokens_per_s(self) -> float:
        """Decode speed. Excludes the first round, which contains the prefill."""
        decode_s = self.total_s - self.ttft_s
        later = self.new_tokens - self._first_round_tokens
        return later / decode_s if decode_s > 0 and later > 0 else 0.0

    _first_round_tokens: int = 0


@dataclass(frozen=True)
class Completion:
    tokens: list[int]
    stats: RequestStats


class SpeculativeEngine:
    """Serves one request at a time. Without a drafter it does plain decoding.

    With ``reuse_prefix`` a request keeps the cached tokens that it shares with the previous
    one, so the next turn of a conversation only reads what is new. The engine must then be the
    only user of its models; call ``reset`` after anything else has touched them.
    """

    def __init__(
        self,
        target: CausalModel,
        drafter: Drafter | None = None,
        policy: DraftPolicy | None = None,
        *,
        reuse_prefix: bool = False,
    ) -> None:
        pair = drafter.model if isinstance(drafter, HybridDrafter) else drafter
        if isinstance(pair, ModelDrafter) and pair.model.vocab_size != target.vocab_size:
            raise ValueError(
                f"target and draft vocabularies differ: "
                f"{target.vocab_size} != {pair.model.vocab_size}"
            )
        self.target = target
        self.drafter = drafter
        self.policy: DraftPolicy = policy or FixedK(4 if drafter else 0)
        self.reuse_prefix = reuse_prefix
        # The caches hold a prefix of these tokens. Empty while that is not certain.
        self._history: list[int] = []

    def reset(self) -> None:
        """Forget the previous request, so that the next one starts from empty caches."""
        self._history = []

    def generate(
        self,
        prompt: Sequence[int],
        max_new_tokens: int,
        params: SamplingParams | None = None,
        *,
        eos_ids: frozenset[int] = frozenset(),
        seed: int | None = None,
    ) -> Completion:
        stats = RequestStats()
        tokens: list[int] = []
        for chunk in self.stream(
            prompt, max_new_tokens, params, eos_ids=eos_ids, seed=seed, stats=stats
        ):
            tokens.extend(chunk)
        return Completion(tokens, stats)

    @torch.inference_mode()
    def stream(
        self,
        prompt: Sequence[int],
        max_new_tokens: int,
        params: SamplingParams | None = None,
        *,
        eos_ids: frozenset[int] = frozenset(),
        seed: int | None = None,
        stats: RequestStats | None = None,
    ) -> Iterator[list[int]]:
        """Yield the tokens committed by each round."""
        if not prompt:
            raise ValueError("prompt must contain at least one token")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        # On a GPU a bad index is not an exception: it breaks CUDA for the whole process.
        if min(prompt) < 0 or max(prompt) >= self.target.vocab_size:
            raise ValueError(f"prompt token ids must be in [0, {self.target.vocab_size})")
        params = params or SamplingParams()
        stats = stats if stats is not None else RequestStats()
        stats.prompt_tokens = len(prompt)
        device = self.target.device
        generator = None
        if seed is not None:
            generator = torch.Generator(device).manual_seed(seed)

        # The caches still hold the previous request.
        kept = self._shared_prefix(prompt)
        self.target.rollback(kept)
        if self.drafter:
            self.drafter.rollback(kept)
        stats.cached_tokens = kept

        tokens = list(prompt)
        start = time.perf_counter()
        while stats.new_tokens < max_new_tokens:
            self._history = []  # Stays empty if this round fails halfway.
            # A round commits up to k + 1 tokens; never draft past the budget.
            k = min(self.policy.next_k(), max_new_tokens - stats.new_tokens - 1)
            draft = Draft(torch.empty(0, dtype=torch.long, device=device))
            if self.drafter and k > 0:
                draft = self.drafter.propose(tokens, k, params, generator)

            pending = torch.tensor(tokens[self.target.length :], device=device)
            logits = self.target.forward(torch.cat([pending, draft.ids]), keep=len(draft) + 1)
            verdict = verify(logits, draft, params, generator)

            # The caches now hold rejected tokens. The last committed token is never
            # cached: it is the input of the next round.
            valid = len(tokens) + verdict.accepted
            self.target.rollback(valid)
            if self.drafter:
                self.drafter.rollback(valid)
            self.policy.update(len(draft), verdict.accepted)

            chunk = verdict.tokens
            stop = next((i for i, t in enumerate(chunk) if t in eos_ids), None)
            if stop is not None:
                chunk = chunk[: stop + 1]
                self.target.rollback(min(valid, len(tokens) + len(chunk)))
                if self.drafter:
                    self.drafter.rollback(self.target.length)
            tokens.extend(chunk)
            self._history = tokens

            stats.rounds += 1
            stats.new_tokens += len(chunk)
            stats.drafted += len(draft)
            stats.accepted += verdict.accepted
            stats.judged += min(verdict.accepted + 1, len(draft))
            stats.accepted_per_round.append(verdict.accepted)
            stats.total_s = time.perf_counter() - start
            if stats.rounds == 1:
                stats.ttft_s = stats.total_s
                stats._first_round_tokens = len(chunk)
            yield chunk
            if stop is not None:
                return

    def _shared_prefix(self, prompt: Sequence[int]) -> int:
        """How many tokens of ``prompt`` are already in the target's cache."""
        if not self.reuse_prefix:
            return 0
        # The last prompt token is always read again: its logits pick the first new token.
        limit = min(len(prompt) - 1, self.target.length, len(self._history))
        for i in range(limit):
            if prompt[i] != self._history[i]:
                return i
        return limit
