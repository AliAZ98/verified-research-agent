"""Exercise tests check the reference solution by default. To check your own work:

    $env:EXERCISE_TARGET = "starter"; .venv\\Scripts\\python -m pytest exercises\\01_basic_tools
    (Linux: EXERCISE_TARGET=starter pytest exercises/01_basic_tools)
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.fixture()
def target(request):
    """The module under test: solution.py (default) or starter.py next to the test file."""
    name = os.environ.get("EXERCISE_TARGET", "solution")
    path = Path(request.path).parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"exercise_{path.parent.name}_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def run_ctx():
    from core.observation import RunContext, reset_current_run, set_current_run

    context = RunContext(task="exercise")
    token = set_current_run(context)
    yield context
    reset_current_run(token)
