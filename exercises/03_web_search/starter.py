"""Exercise 03: search with provider fallback, deduplication and domain filters. See README.md."""

from __future__ import annotations

from typing import Callable
from urllib.parse import urlsplit  # noqa: F401


def normalize_url(url: str) -> str:
    # TODO
    raise NotImplementedError


def filter_results(results: list[dict], exclude_domains: list[str] = ()) -> list[dict]:
    # TODO
    raise NotImplementedError


def search_with_fallback(query: str, providers: list[tuple[str, Callable[[str], list[dict]]]]):
    # TODO
    raise NotImplementedError
