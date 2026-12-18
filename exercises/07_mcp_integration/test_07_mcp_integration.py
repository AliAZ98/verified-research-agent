import os
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).parent
SERVER = HERE / ("starter_server.py" if os.environ.get("EXERCISE_TARGET") == "starter" else "solution_server.py")


def test_safe_tools_filters_and_renames(target):
    tools = [SimpleNamespace(name="word_count"), SimpleNamespace(name="delete_notes")]
    assert [t.name for t in target.safe_tools(tools)] == ["helpers__word_count"]
    tools = [SimpleNamespace(name="word_count"), SimpleNamespace(name="delete_notes")]
    assert len(target.safe_tools(tools, read_only=False)) == 2


def test_server_parameters(target):
    params = target.server_parameters(str(SERVER))
    assert params.args == [str(SERVER)] and "python" in Path(params.command).name.lower()


@pytest.mark.mcp
def test_round_trip_through_a_real_mcp_server(target):
    assert target.count_words_via_mcp("conformal prediction for segmentation", str(SERVER)) == 4
