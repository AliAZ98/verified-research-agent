"""Exercise 07, reference solution."""

from __future__ import annotations

import sys

WRITE_PREFIXES = ("delete", "create", "update", "send", "write")


def server_parameters(script: str):
    from mcp import StdioServerParameters

    return StdioServerParameters(command=sys.executable, args=[script])


def safe_tools(tools: list, read_only: bool = True, prefix: str = "helpers") -> list:
    kept = []
    for t in tools:
        if read_only and t.name.lower().startswith(WRITE_PREFIXES):
            continue
        t.name = f"{prefix}__{t.name}"
        kept.append(t)
    return kept


def count_words_via_mcp(text: str, script: str) -> int:
    from smolagents import MCPClient

    with MCPClient(server_parameters(script), structured_output=False) as tools:
        by_name = {t.name: t for t in safe_tools(list(tools))}
        return int(str(by_name["helpers__word_count"](text=text)).strip())
