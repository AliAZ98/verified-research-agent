"""MCPManager: connect, discover, namespace, register and disconnect MCP servers.

    manager = MCPManager()
    manager.status()                    # every configured server and why it is (not) ready
    manager.connect("time", registry)   # starts/joins the server, registers its tools as time__<tool>
    manager.disconnect("time", registry)
    manager.shutdown()                  # closes everything (also runs automatically at exit)

How tools are adapted (see adapt_tool):
- names get the server as prefix, `time__get_current_time`, so two servers cannot clash with each other or with
  native tools;
- `permissions: read_only` drops tools whose names look like writes (config `write_patterns`), and
  `allow_tools`/`deny_tools` filter by exact name;
- every tool gets a ToolSpec (category from the config, provider `mcp:<server>`), so selection, permission checks,
  confirmation, observation logging and the UI treat MCP tools exactly like native ones; tools from servers that
  are not `trust: official` are marked as returning untrusted content.

Uses smolagents' MCPClient (which wraps mcpadapt) - the interface recommended by smolagents 1.26.
"""

from __future__ import annotations

import atexit
import logging
import re
import threading

from config.settings import get_settings
from core.exceptions import ConfigError, PermissionDeniedError
from core.tool_registry import ToolRegistry, ToolSpec

from mcp_integration.server_registry import ServerConfig, connection_parameters, load_servers

log = logging.getLogger("agent.mcp")


class MCPManager:
    def __init__(self):
        self.servers: dict[str, ServerConfig] = load_servers()
        self.clients: dict = {}  # name -> MCPClient
        self.tool_names: dict[str, list[str]] = {}  # name -> registered tool names
        self._lock = threading.Lock()
        atexit.register(self.shutdown)

    # ---- information ---------------------------------------------------------------------------------------
    def status(self) -> list[dict]:
        out = []
        for name, s in self.servers.items():
            ready, why = s.status()
            out.append({"name": name, "transport": s.transport, "enabled": s.enabled, "ready": ready,
                        "status": "connected" if name in self.clients else why, "category": s.category,
                        "permissions": s.permissions, "trust": s.trust, "tools": self.tool_names.get(name, []),
                        "source": s.source, "description": s.description})
        return out

    def is_connected(self, name: str) -> bool:
        return name in self.clients

    # ---- lifecycle -----------------------------------------------------------------------------------------
    def connect(self, name: str, registry: ToolRegistry | None = None, force: bool = False) -> list[str]:
        """Connect one server and register its tools. `force` connects even if `enabled: false` (for testing)."""
        from smolagents import MCPClient

        if name not in self.servers:
            raise ConfigError(f"No MCP server named '{name}' in mcp_servers.yaml")
        server = self.servers[name]
        if force:
            server.enabled = True
        ready, why = server.status()
        if not ready:
            raise PermissionDeniedError(f"MCP server '{name}' cannot start: {why}")
        with self._lock:
            if name in self.clients:
                return self.tool_names[name]
            log.info("connecting MCP server %s (%s)", name, server.transport)
            client = MCPClient(connection_parameters(server), structured_output=False,
                               adapter_kwargs={"connect_timeout": server.connect_timeout})
            self.clients[name] = client
            tools = client.get_tools()
            registered = []
            for t in tools:
                spec = self.adapt_tool(server, t)
                if spec is None:
                    continue
                if registry is not None:
                    registry.register(spec)
                registered.append(spec.name)
            self.tool_names[name] = registered
            log.info("MCP server %s: %d tools (%d registered)", name, len(tools), len(registered))
            return registered

    def disconnect(self, name: str, registry: ToolRegistry | None = None) -> None:
        with self._lock:
            client = self.clients.pop(name, None)
            for tool_name in self.tool_names.pop(name, []):
                if registry is not None:
                    registry.unregister(tool_name)
        if client is not None:
            try:
                client.disconnect()
            except Exception as e:  # a server that already died must not block shutdown
                log.warning("error while disconnecting %s: %s", name, e)

    def shutdown(self) -> None:
        for name in list(self.clients):
            self.disconnect(name)

    # ---- adaptation ----------------------------------------------------------------------------------------
    def adapt_tool(self, server: ServerConfig, tool) -> ToolSpec | None:
        original = tool.name
        if server.allow_tools and original not in server.allow_tools:
            return None
        if original in server.deny_tools:
            return None
        if server.permissions == "read_only" and self.looks_like_write(original):
            log.info("hiding write tool %s from read-only server %s", original, server.name)
            return None
        tool.name = f"{server.name}__{re.sub(r'[^0-9a-zA-Z_]', '_', original)}"
        return ToolSpec(
            name=tool.name, category=server.category, description=" ".join((tool.description or "").split())[:300],
            provider=f"mcp:{server.name}", tags=["mcp", server.name], requires_network=server.transport != "stdio",
            risk_level="medium" if server.permissions == "read_write" else "low",
            writes_external=server.permissions == "read_write" and self.looks_like_write(original),
            source=f"mcp:{server.name}", reference=server.source, untrusted_output=server.trust != "official",
            tool=tool,
        )

    @staticmethod
    def looks_like_write(tool_name: str) -> bool:
        patterns = get_settings().mcp_servers.get("defaults", {}).get("write_patterns", [])
        low = tool_name.lower()
        return any(low.startswith(p) or f"_{p}" in low for p in patterns)
