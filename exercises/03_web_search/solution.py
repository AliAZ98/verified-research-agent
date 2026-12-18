"""Exercise 03, reference solution."""

from __future__ import annotations

from typing import Callable
from urllib.parse import urlsplit


def normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    host = parts.netloc.lower().removeprefix("www.")
    path = parts.path.rstrip("/")
    query = f"?{parts.query}" if parts.query else ""
    return f"{parts.scheme.lower()}://{host}{path}{query}"


def _domain(url: str) -> str:
    return urlsplit(url).netloc.lower().removeprefix("www.")


def filter_results(results: list[dict], exclude_domains: list[str] = ()) -> list[dict]:
    excluded = [d.lower().removeprefix("www.") for d in exclude_domains]
    seen, out = set(), []
    for r in results:
        key = normalize_url(r["url"])
        d = _domain(r["url"])
        if key in seen or any(d == x or d.endswith("." + x) for x in excluded):
            continue
        seen.add(key)
        out.append(r)
    return out


def search_with_fallback(query: str, providers: list[tuple[str, Callable[[str], list[dict]]]]):
    errors = []
    for name, search in providers:
        try:
            results = search(query)
        except Exception as e:  # one provider failing must not stop the others
            errors.append(f"{name}: {e}")
            continue
        if results:
            return name, results, errors
        errors.append(f"{name}: no results")
    return "", [], errors
