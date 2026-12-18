"""Exercise 04, reference solution."""

from __future__ import annotations

import re


def split_passages(text: str, max_chars: int = 600) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    passages, current = [], ""
    for p in paragraphs:
        if current and len(current) + len(p) + 2 > max_chars:
            passages.append(current)
            current = p
        else:
            current = f"{current}\n\n{p}" if current else p
    if current:
        passages.append(current)
    return passages


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3}


def best_passages(text: str, query: str, k: int = 3, max_chars: int = 600) -> list[str]:
    passages = split_passages(text, max_chars)
    wanted = _words(query)
    scored = [(len(wanted & _words(p)), i) for i, p in enumerate(passages)]
    top = sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))[:k]
    return [passages[i] for _, i in sorted(top, key=lambda s: s[1])]


def outline(markdown: str) -> list[tuple[int, str]]:
    return [(len(m.group(1)), m.group(2).strip()) for m in re.finditer(r"^(#{1,6})\s+(.*)$", markdown, re.M)]
