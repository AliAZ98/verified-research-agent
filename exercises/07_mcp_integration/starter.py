"""Exercise 07: connect an MCP server to smolagents safely. See README.md."""

from __future__ import annotations

import sys  # noqa: F401

WRITE_PREFIXES = ("delete", "create", "update", "send", "write")


def server_parameters(script: str):
    # TODO
    raise NotImplementedError


def safe_tools(tools: list, read_only: bool = True, prefix: str = "helpers") -> list:
    # TODO
    raise NotImplementedError


def count_words_via_mcp(text: str, script: str) -> int:
    # TODO
    raise NotImplementedError
