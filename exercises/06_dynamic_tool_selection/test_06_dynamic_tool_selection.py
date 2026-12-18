import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from _catalog import CATALOG  # noqa: E402


@pytest.mark.parametrize("task,expected", [
    ("What is 100 dollar in lira right now?", "get_exchange_rate"),
    ("Will it rain in Ankara?", "get_current_weather"),
    ("Find a preprint about conformal prediction", "search_arxiv"),
    ("Find an implementation repo of MedNeXt", "search_github_repositories"),
    ("How much VRAM is free?", "inspect_gpu"),
])
def test_right_tool_first(target, task, expected):
    assert target.select_tools(task, CATALOG, k=3)[0] == expected


def test_always_tools_come_first_and_budget_holds(target):
    chosen = target.select_tools("weather and exchange rate", CATALOG, always=("calculate",), k=2)
    assert chosen[0] == "calculate" and len(chosen) == 2


def test_nothing_matches(target):
    assert target.select_tools("zzz qqq", CATALOG, always=("calculate",), k=4) == ["calculate"]
