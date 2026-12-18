"""Tool registration: discovery, metadata, availability, enable/disable, search."""

import inspect

import pytest

from core.tool_registry import CATEGORIES, ToolRegistry, agent_tool


def test_discovers_all_native_tools_without_import_errors(registry):
    assert len(registry) >= 90
    assert registry.import_errors == {}


def test_every_tool_has_valid_metadata(registry):
    for spec in registry.all():
        assert spec.category in CATEGORIES, spec.name
        assert spec.description and len(spec.description) > 20, spec.name
        assert spec.risk_level in ("low", "medium", "high"), spec.name
        for arg, info in spec.inputs.items():
            assert info.get("description"), f"{spec.name}.{arg} has no description"
            assert info.get("type"), f"{spec.name}.{arg} has no type"


def test_native_tool_functions_have_type_hints_and_docstrings(registry):
    for spec in registry.all():
        if spec.source != "native":
            continue
        fn = spec.tool.forward
        target = getattr(fn, "__wrapped__", fn)
        assert spec.tool.description, spec.name
        hints = inspect.signature(target).parameters
        assert all(p.annotation is not inspect.Parameter.empty for n, p in hints.items() if n != "self"), spec.name


def test_application_tools_are_unavailable_without_credentials(registry, monkeypatch):
    for env in ("GITHUB_TOKEN", "NOTION_TOKEN", "SLACK_BOT_TOKEN", "DISCORD_WEBHOOK_URL"):
        monkeypatch.delenv(env, raising=False)
    for name in ("github_my_issues", "github_create_issue", "notion_search", "slack_post_message",
                 "discord_send_message"):
        ok, problems = registry.get(name).availability()
        assert not ok and any("credential" in p for p in problems), name
    usable = {s.name for s in registry.usable(["applications"])}
    assert "github_create_issue" not in usable


def test_credentials_make_a_tool_available(registry, monkeypatch):
    monkeypatch.setenv("NOTION_TOKEN", "dummy")
    assert registry.get("notion_search").available


def test_write_tools_are_marked(registry):
    for name in ("gmail_send_email", "calendar_create_event", "github_create_issue", "slack_post_message",
                 "discord_send_message"):
        spec = registry.get(name)
        assert spec.writes_external and spec.risk_level == "high", name
    assert registry.get("write_file").writes_local


def test_no_delete_tool_exists(registry):
    assert not [s.name for s in registry.all() if "delete" in s.name]


def test_enable_disable(registry):
    registry.set_enabled("calculate", False)
    try:
        assert "calculate" not in {s.name for s in registry.usable()}
        assert "TOOL ERROR" in str(registry.get("calculate").tool(expression="1+1"))
    finally:
        registry.set_enabled("calculate", True)
    assert "2" in str(registry.get("calculate").tool(expression="1+1"))


def test_search_finds_tools_by_meaning_words(registry):
    names = [s.name for s in registry.search("weather")]
    assert "get_current_weather" in names
    assert [s.name for s in registry.search("arxiv", category="research")][0] == "search_arxiv"


def test_register_a_plain_smolagents_tool():
    from smolagents import tool

    reg = ToolRegistry()

    @tool
    def shout_text(text: str) -> str:
        """Returns the text in capitals.

        Args:
            text: Any text.
        """
        return text.upper()

    spec = reg.register_tool(shout_text, category="local")
    assert reg.get("shout_text") is spec
    assert spec.tool(text="hi") == "HI"
    reg.unregister("shout_text")
    assert "shout_text" not in reg


def test_agent_tool_validates_its_metadata():
    with pytest.raises(ValueError):
        agent_tool(category="nonsense")
    with pytest.raises(ValueError):
        agent_tool(category="local", risk_level="extreme")


def test_to_dict_is_serialisable(registry):
    import json

    json.dumps([s.to_dict() for s in registry.all()])


def test_no_shell_tool_exists(registry, settings):
    assert not [s.name for s in registry.all() if any(w in s.name for w in ("shell", "command", "subprocess"))]
    assert settings.permissions.get("execution", {}).get("allow_shell") is False
