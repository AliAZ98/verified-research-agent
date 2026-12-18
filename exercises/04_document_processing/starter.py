"""Exercise 04: passages, relevance and document outline. See README.md."""

from __future__ import annotations

import re  # noqa: F401


def split_passages(text: str, max_chars: int = 600) -> list[str]:
    # TODO
    raise NotImplementedError


def best_passages(text: str, query: str, k: int = 3, max_chars: int = 600) -> list[str]:
    # TODO
    raise NotImplementedError


def outline(markdown: str) -> list[tuple[int, str]]:
    # TODO
    raise NotImplementedError
