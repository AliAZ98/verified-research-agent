"""MCP configuration, policy filters and the full lifecycle with the local time server."""

from types import SimpleNamespace

import pytest

from core.exceptions import MissingCredentialsError, PermissionDeniedError
from mcp_integration.manager import MCPManager
from mcp_integration.server_registry import ServerConfig, connection_parameters, load_servers


def test_config_loads_and_only_time_is_enabled():
    servers = load_servers()
    assert {"time", "github", "playwright", "firecrawl", "tavily", "google_workspace", "filesystem",
            "memory", "arxiv"} <= set(servers)
    assert [n for n, s in servers.items() if s.enabled] == ["time"]


def test_disabled_and_misconfigured_servers_explain_why(monkeypatch):
    monkeypatch.delenv("NOPE_TOKEN", raising=False)
    off = ServerConfig("x", "stdio", enabled=False, command="python")
    assert off.status() == (False, "disabled in mcp_servers.yaml")
    no_program = ServerConfig("x", "stdio", enabled=True, command="surely-not-installed-xyz")
    assert "missing program" in no_program.status()[1]
    no_key = ServerConfig("x", "streamable-http", enabled=True, url="https://x.test/mcp?key=${NOPE_TOKEN}")
    assert "NOPE_TOKEN" in no_key.status()[1]
    with pytest.raises(MissingCredentialsError):
        connection_parameters(no_key)


def test_http_parameters_expand_secrets_from_the_environment(monkeypatch):
    monkeypatch.setenv("SOME_KEY", "secret")
    server = ServerConfig("x", "streamable-http", enabled=True, url="https://x.test/mcp",
                          headers={"Authorization": "Bearer ${SOME_KEY}"})
    params = connection_parameters(server)
    assert params["url"] == "https://x.test/mcp" and params["headers"]["Authorization"] == "Bearer secret"


def test_stdio_servers_are_refused_in_public_mode(public_mode):
    server = ServerConfig("x", "stdio", enabled=True, command="{python}")
    assert server.status() == (False, "stdio servers are disabled in public mode")


def test_connecting_a_disabled_server_is_refused():
    with pytest.raises(PermissionDeniedError):
        MCPManager().connect("github")


def test_write_tools_are_hidden_from_read_only_servers():
    manager = MCPManager()
    server = ServerConfig("gh", "stdio", permissions="read_only", category="research")
    fake = lambda name: SimpleNamespace(name=name, description="d")  # noqa: E731
    assert manager.adapt_tool(server, fake("create_issue")) is None
    assert manager.adapt_tool(server, fake("delete_file")) is None
    spec = manager.adapt_tool(server, fake("search-code"))
    assert spec.name == "gh__search_code" and spec.source == "mcp:gh" and spec.category == "research"


def test_allow_and_deny_lists():
    manager = MCPManager()
    server = ServerConfig("p", "stdio", allow_tools=["search_papers"], deny_tools=["download"])
    fake = lambda name: SimpleNamespace(name=name, description="d")  # noqa: E731
    assert manager.adapt_tool(server, fake("download_pdf")) is None
    assert manager.adapt_tool(server, fake("search_papers")) is not None


@pytest.mark.mcp
def test_time_server_lifecycle(registry, run_ctx):
    pytest.importorskip("mcp_server_time")
    manager = MCPManager()
    try:
        names = manager.connect("time", registry)
        assert "time__get_current_time" in names and manager.is_connected("time")
        out = str(registry.get("time__get_current_time").tool(timezone="Asia/Tokyo"))
        assert "Asia/Tokyo" in out
        assert run_ctx.observations[-1].tool_name == "time__get_current_time"
        assert manager.connect("time", registry) == names  # connecting twice reuses the connection
    finally:
        manager.disconnect("time", registry)
    assert not manager.is_connected("time") and "time__get_current_time" not in registry
