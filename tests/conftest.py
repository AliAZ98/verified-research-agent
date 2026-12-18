"""Shared fixtures.

Default `pytest` runs everything that needs no internet and no model (unit, mock, registration, selection, permission,
MCP lifecycle with the local time server, and end-to-end runs with a scripted model). Real API calls are marked
`network`, real model runs `llm`:

    pytest                 # offline suite
    pytest -m network      # live public APIs
    pytest -m llm          # live agent runs with Ollama
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import get_settings  # noqa: E402
from core.observation import RunContext, reset_current_run, set_current_run  # noqa: E402
from core.permissions import confirmations  # noqa: E402
from core.tool_registry import ToolRegistry  # noqa: E402


@pytest.fixture(scope="session")
def registry() -> ToolRegistry:
    return ToolRegistry.default()


@pytest.fixture()
def run_ctx():
    """A fresh RunContext set as the current run, so tools record their sources and observations in it."""
    context = RunContext(task="test")
    token = set_current_run(context)
    yield context
    reset_current_run(token)


@pytest.fixture()
def settings():
    return get_settings()


@pytest.fixture()
def public_mode(settings, monkeypatch):
    monkeypatch.setitem(settings.permissions, "public_mode", True)
    yield settings


@pytest.fixture()
def test_dir(settings):
    """A scratch folder inside the workspace (the file tools may only touch approved folders)."""
    import shutil

    path = settings.workspace_dir / "_pytest"
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def _clean_confirmations():
    confirmations.interactive_callback = None
    confirmations.pending.clear()
    yield
    confirmations.interactive_callback = None
    confirmations.pending.clear()


@pytest.fixture(autouse=True)
def _no_http_cache(monkeypatch, tmp_path):
    """Each test gets its own empty HTTP cache, so a cached real response never hides a mock."""
    import core.http as http

    monkeypatch.setattr(http, "_cache_path", lambda: tmp_path / "http_cache.sqlite")
