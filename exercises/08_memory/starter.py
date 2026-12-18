"""Exercise 08: short-term memory with redaction. See README.md."""

from __future__ import annotations

import re  # noqa: F401


def redact(text: str) -> str:
    # TODO
    raise NotImplementedError


class SlidingMemory:
    def __init__(self, max_turns: int = 4, max_chars: int = 200):
        # TODO
        raise NotImplementedError

    def add(self, role: str, text: str) -> None:
        raise NotImplementedError

    def context(self, new_request: str) -> str:
        raise NotImplementedError

    def remember(self, key: str, value: str) -> None:
        raise NotImplementedError

    def recall(self, key: str) -> str | None:
        raise NotImplementedError
