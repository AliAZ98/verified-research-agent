"""Memory, log redaction, the CLI commands and the UI's building blocks."""

import json
import logging

import pytest

from core.logging_setup import redact
from core.memory import ConversationMemory, MemoryStore
from core.observation import Observation, now_iso
from interfaces.cli import main


# ---- memory ---------------------------------------------------------------------------------------------------
def test_conversation_context_keeps_recent_turns():
    memory = ConversationMemory(max_turns_in_context=2)
    for i in range(4):
        memory.add("user", f"question {i}")
    context = memory.as_context("new question")
    assert "question 3" in context and "question 0" not in context and context.rstrip().endswith("new question")


def test_memory_store_history_tools_and_facts(tmp_path):
    store = MemoryStore(path=tmp_path / "m.sqlite")
    session = store.new_session("t")
    store.add_message(session, "user", "my key is sk-abcdefghijklmnopqrstuvwxyz123456")
    store.add_tool_execution(session, "run1", Observation("calculate", "local", True, {"expression": "1+1"},
                                                          "2", [], now_iso(), 0.01))
    store.remember("favourite_model", "MedNeXt")
    history = store.history(session)
    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in history[0]["text"]
    assert store.recall()["favourite_model"] == "MedNeXt"
    assert store.tool_stats()[0]["tool"] == "calculate"


# ---- logging --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("secret", ["hf_abcdefghijklmnopqrstuvwxyz1234", "ghp_abcdefghijklmnopqrstuvwxyz123456",
                                    "sk-ant-abcdefghijklmnopqrstuvwxyz", "AIzaSyA1234567890abcdefghijklmnopqrstu"])
def test_secrets_are_redacted(secret):
    assert secret not in redact(f"token={secret} and more")


def test_secret_env_values_are_redacted(monkeypatch):
    monkeypatch.setenv("MY_SERVICE_API_KEY", "plain-looking-value-123")
    assert "plain-looking-value-123" not in redact("calling with plain-looking-value-123")


def test_log_records_with_numbers_still_format(caplog):
    from core.logging_setup import RedactingFilter

    record = logging.LogRecord("x", logging.INFO, "f", 1, "%d tools from %s", (3, "hf_abcdefghijklmnopqrstuvwxyz1234"),
                               None)
    RedactingFilter().filter(record)
    assert record.getMessage().startswith("3 tools") and "hf_abc" not in record.getMessage()


# ---- CLI ------------------------------------------------------------------------------------------------------
def test_cli_list_tools_json(capsys):
    assert main(["--list-tools", "--json"]) == 0
    tools = json.loads(capsys.readouterr().out)
    assert len(tools) >= 90 and {"name", "category", "available"} <= set(tools[0])


@pytest.mark.parametrize("flag", ["--list-providers", "--list-mcp", "--list-profiles", "--doctor"])
def test_cli_listing_commands(flag, capsys):
    assert main([flag]) == 0
    assert capsys.readouterr().out.strip()


def test_cli_test_tool_offline(capsys):
    assert main(["--test-tool", "calculate", "--args", '{"expression": "16*1024"}']) == 0
    assert "16384" in capsys.readouterr().out


def test_cli_select_shows_tools(capsys):
    assert main(["--select", "Inspect my GPU memory", "--profile", "computer_vision"]) == 0
    assert "inspect_gpu" in capsys.readouterr().out


def test_cli_unknown_tool(capsys):
    assert main(["--test-tool", "no_such_tool"]) == 2


# ---- UI -------------------------------------------------------------------------------------------------------
def test_architecture_nodes_follow_events():
    from interfaces.gradio_app import architecture_svg, event_nodes

    assert event_nodes("tool_called", {"category": "research", "tool": "search_arxiv"}) == ["research"]
    assert set(event_nodes("tool_finished", {"category": "internet", "tool": "time__get_current_time"})) == {
        "internet", "mcp", "verification"}
    assert event_nodes("verification", {}) == ["verification"]
    svg = architecture_svg(["agent"], {"request", "selection"})
    assert svg.startswith("<svg") and "Smolagents CodeAgent" in svg


def test_ui_builds(registry):
    pytest.importorskip("gradio")
    from interfaces.gradio_app import build_app, tool_rows

    assert len(tool_rows()) >= 90
    assert all(r[1] == "research" for r in tool_rows(category="research"))
    assert build_app() is not None


def test_token_counts_are_not_redacted():
    from core.logging_setup import redact_obj

    out = redact_obj({"input_tokens": 120, "api_token": "abc", "github_token": "x"})
    assert out["input_tokens"] == 120 and out["api_token"] == "[REDACTED]"
