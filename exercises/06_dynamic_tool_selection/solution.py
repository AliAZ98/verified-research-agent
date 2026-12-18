"""Exercise 06, reference solution."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _catalog import STOP, SYNONYMS  # noqa: E402


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in STOP]


def select_tools(task: str, catalog: list[dict], always: tuple[str, ...] = (), k: int = 5) -> list[str]:
    words = _words(task)
    words += [SYNONYMS[w] for w in words if w in SYNONYMS]
    scored = []
    for tool in catalog:
        if tool["name"] in always:
            continue
        name, tags = set(tool["name"].split("_")), {t.lower() for t in tool["tags"]}
        desc = set(_words(tool["description"]))
        score = sum(3 * (w in name) + 2 * (w in tags) + (w in desc) for w in words)
        if score > 0:
            scored.append((-score, tool["name"]))
    chosen = list(always)
    for _, name in sorted(scored):
        if len(chosen) >= k:
            break
        chosen.append(name)
    return chosen[:max(k, len(always))]
