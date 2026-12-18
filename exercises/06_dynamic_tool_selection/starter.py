"""Exercise 06: a keyword tool selector. See README.md."""

from __future__ import annotations

import re  # noqa: F401
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _catalog import STOP, SYNONYMS  # noqa: E402,F401


def select_tools(task: str, catalog: list[dict], always: tuple[str, ...] = (), k: int = 5) -> list[str]:
    # TODO
    raise NotImplementedError
