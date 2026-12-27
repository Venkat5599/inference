"""Incremental decoding and stop strings."""

from __future__ import annotations

import random
from collections.abc import Sequence

import pytest

from specdec.text import TextStream


def decode_bytes(tokens: Sequence[int]) -> str:
    """One token per byte, so that one character can need up to four tokens."""
    return bytes(tokens).decode("utf-8", errors="replace")


def stream(text: str, stop: Sequence[str] = (), seed: int = 0) -> tuple[str, bool]:
    rng = random.Random(seed)
    data = list(text.encode())
    decoder, out = TextStream(decode_bytes, stop), ""
    while data:
        n = rng.randint(1, 5)
        out += decoder.push(data[:n])
        assert "\ufffd" not in out
        data = data[n:]
    return out + decoder.finish(), decoder.stopped


@pytest.mark.parametrize("seed", range(20))
def test_pieces_add_up_to_the_whole_text(seed: int) -> None:
    text = "naïve café, 日本語, 🙂🙃 and plain text"
    assert stream(text, seed=seed) == (text, False)
    # A stop string that nearly matches must not lose or delay text for good.
    assert stream(text, ["plain test", "🙂🙂"], seed) == (text, False)


@pytest.mark.parametrize("seed", range(20))
def test_stop_string_is_found_across_rounds_and_never_shown(seed: int) -> None:
    assert stream("one two</end> three", ["</end>"], seed) == ("one two", True)
    assert stream("a STOP b HALT", ["HALT", "STOP"], seed) == ("a ", True)


def test_text_is_released_as_soon_as_it_is_certain() -> None:
    decoder = TextStream(decode_bytes, ["END"])
    assert decoder.push(b"hello E") == "hello "
    assert decoder.push(b"N") == ""
    assert decoder.push(b"T") == "ENT"
    assert decoder.push(b"END more") == ""
    assert decoder.push(b"x") == decoder.finish() == ""


def test_unfinished_character_is_shown_at_the_end() -> None:
    decoder = TextStream(decode_bytes)
    assert decoder.push("é".encode()[:1]) == ""
    assert decoder.finish() == "\ufffd"


def test_only_a_short_window_is_decoded() -> None:
    longest = 0

    def decode(tokens: Sequence[int]) -> str:
        nonlocal longest
        longest = max(longest, len(tokens))
        return decode_bytes(tokens)

    decoder = TextStream(decode)
    for _ in range(500):
        decoder.push(b"abcd")
    assert longest <= 8
