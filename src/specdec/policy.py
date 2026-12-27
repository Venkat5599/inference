"""How many tokens to draft per round."""

from __future__ import annotations

from typing import Protocol


def expected_tokens(acceptance: float, k: int) -> float:
    """Mean tokens per round when each draft token is accepted independently."""
    if acceptance >= 1:
        return float(k + 1)
    return (1 - acceptance ** (k + 1)) / (1 - acceptance)


def predicted_speedup(acceptance: float, k: int, cost_ratio: float) -> float:
    """Speedup over plain decoding when one draft step costs ``cost_ratio`` target steps.

    Assumes verifying ``k + 1`` tokens costs the same as decoding one, which holds while
    the target is limited by memory bandwidth rather than compute.
    """
    return expected_tokens(acceptance, k) / (1 + k * cost_ratio)


class DraftPolicy(Protocol):
    def next_k(self) -> int: ...

    def update(self, drafted: int, accepted: int) -> None: ...


class FixedK:
    def __init__(self, k: int) -> None:
        if k < 0:
            raise ValueError("k must be >= 0")
        self.k = k

    def next_k(self) -> int:
        return self.k

    def update(self, drafted: int, accepted: int) -> None:
        pass


class AdaptiveK:
    """Picks the ``k`` with the best predicted speedup from the recent acceptance rate.

    ``k = 0`` (plain decoding) is a valid choice, so a bad draft model costs little. The
    policy then drafts one token every ``probe_every`` rounds to notice if things improve.
    """

    def __init__(
        self,
        cost_ratio: float,
        max_k: int = 8,
        prior: float = 0.7,
        decay: float = 0.9,
        probe_every: int = 16,
    ) -> None:
        if cost_ratio < 0 or max_k < 1 or not 0 < decay < 1 or probe_every < 1:
            raise ValueError("invalid adaptive policy settings")
        self.cost_ratio = cost_ratio
        self.max_k = max_k
        self.probe_every = probe_every
        self._decay = decay
        # Decayed counts; the prior weighs as much as four observed tokens.
        self._hits, self._trials = 4 * prior, 4.0
        self._idle = 0

    @property
    def acceptance(self) -> float:
        return self._hits / self._trials

    def best(self) -> tuple[float, int]:
        """The highest predicted speedup, and the draft length that gives it."""
        speedup, shortest = max(
            (predicted_speedup(self.acceptance, k, self.cost_ratio), -k)
            for k in range(self.max_k + 1)
        )
        return speedup, -shortest

    def next_k(self) -> int:
        _, best = self.best()
        if best > 0:
            self._idle = 0
            return best
        self._idle += 1
        if self._idle >= self.probe_every:
            self._idle = 0
            return 1
        return 0

    def update(self, drafted: int, accepted: int) -> None:
        if drafted == 0:
            return
        # Tokens after the first rejection were never judged, so they are not trials.
        trials = min(accepted + 1, drafted)
        self._hits = self._decay * self._hits + accepted
        self._trials = self._decay * self._trials + trials
