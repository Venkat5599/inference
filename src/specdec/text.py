"""Turning a stream of tokens into a stream of text."""

from __future__ import annotations

from collections.abc import Callable, Sequence

Decode = Callable[[Sequence[int]], str]


class TextStream:
    """Decodes tokens as they arrive and stops at the first stop string.

    A character can span several tokens and a stop string can span several rounds, so text is
    held back while it could still turn into something else. Only a short window of tokens is
    decoded each time, so the cost does not grow with the length of the reply.
    """

    def __init__(self, decode: Decode, stop: Sequence[str] = ()) -> None:
        self._decode = decode
        self._stop = [s for s in stop if s]
        self._tokens: list[int] = []
        self._start = 0  # Decoding starts here, because a token's text depends on its neighbours.
        self._done = 0  # The text of the tokens before this one has been produced.
        self._held = ""
        self.stopped = False

    def push(self, tokens: Sequence[int]) -> str:
        """Add tokens and return the text that is now certain."""
        if self.stopped:
            return ""
        self._tokens.extend(tokens)
        old = self._decode(self._tokens[self._start : self._done])
        new = self._decode(self._tokens[self._start :])
        if len(new) <= len(old) or new.endswith("\ufffd"):
            return ""
        self._start, self._done = self._done, len(self._tokens)
        return self._release(new[len(old) :], final=False)

    def finish(self) -> str:
        """Return whatever is still held back."""
        if self.stopped:
            return ""
        old = self._decode(self._tokens[self._start : self._done])
        new = self._decode(self._tokens[self._start :])
        self._start = self._done = len(self._tokens)
        return self._release(new[len(old) :], final=True)

    def _release(self, text: str, final: bool) -> str:
        text = self._held + text
        self._held = ""
        found = [at for at in (text.find(s) for s in self._stop) if at >= 0]
        if found:
            self.stopped = True
            return text[: min(found)]
        if final:
            return text
        # Hold back the longest ending that is the beginning of a stop string.
        keep = max(
            (n for s in self._stop for n in range(1, len(s)) if text.endswith(s[:n])), default=0
        )
        self._held = text[len(text) - keep :]
        return text[: len(text) - keep]
