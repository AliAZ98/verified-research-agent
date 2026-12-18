"""Exercise 08, reference solution."""

from __future__ import annotations

import re

SECRET = re.compile(r"sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}")


def redact(text: str) -> str:
    return SECRET.sub("[REDACTED]", text)


class SlidingMemory:
    def __init__(self, max_turns: int = 4, max_chars: int = 200):
        self.max_turns, self.max_chars = max_turns, max_chars
        self.turns: list[tuple[str, str]] = []
        self.facts: dict[str, str] = {}

    def add(self, role: str, text: str) -> None:
        text = redact(text)
        if len(text) > self.max_chars:
            text = text[: self.max_chars] + "…"
        self.turns.append((role, text))

    def context(self, new_request: str) -> str:
        recent = self.turns[-self.max_turns:]
        lines = [f"{role}: {text}" for role, text in recent]
        return ("\n".join(lines) + "\n\n" if lines else "") + f"Current request: {new_request}"

    def remember(self, key: str, value: str) -> None:
        self.facts[key] = redact(value)

    def recall(self, key: str) -> str | None:
        return self.facts.get(key)
