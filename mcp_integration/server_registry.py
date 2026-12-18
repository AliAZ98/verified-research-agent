"""Reads config/mcp_servers.yaml and turns each entry into connection parameters for smolagents' MCPClient.

(This package is called `mcp_integration`, not `mcp`, because a local folder named `mcp` would hide the real `mcp`
package that smolagents imports.)

Placeholders in commands, args, env, url and headers:
    {python}   this project's Python interpreter
    {project}  the project root folder
    ${VAR}     the environment variable VAR; if it is missing, the server is reported as "missing credentials"
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from dataclasses import dataclass, field

from config.settings import PROJECT_ROOT, get_settings
from core.exceptions import ConfigError, MissingCredentialsError

_ENV = re.compile(r"\$\{([A-Z0-9_]+)\}")
TRANSPORTS = ("stdio", "streamable-http", "sse")


@dataclass
class ServerConfig:
    name: str
    transport: str
    enabled: bool = False
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    category: str = "internet"
    permissions: str = "read_only"
    allow_tools: list[str] = field(default_factory=list)
    deny_tools: list[str] = field(default_factory=list)
    requires: list[str] = field(default_factory=list)
    trust: str = "community"
    source: str = ""
    description: str = ""
    connect_timeout: int = 30

    def missing_env(self) -> list[str]:
        text = " ".join([self.command, *self.args, *self.env.values(), self.url, *self.headers.values()])
        return [v for v in _ENV.findall(text) if not os.environ.get(v)]

    def missing_programs(self) -> list[str]:
        needed = list(self.requires)
        if self.transport == "stdio" and self.command and not self.command.startswith("{"):
            needed.append(self.command)
        return [p for p in dict.fromkeys(needed) if shutil.which(p) is None]

    def status(self) -> tuple[bool, str]:
        """(ready to connect?, explanation) without starting anything."""
        if not self.enabled:
            return False, "disabled in mcp_servers.yaml"
        if self.missing_programs():
            return False, f"missing program(s): {', '.join(self.missing_programs())}"
        if self.missing_env():
            return False, f"missing credential(s): {', '.join(self.missing_env())}"
        if self.transport == "stdio" and settings_public():
            return False, "stdio servers are disabled in public mode"
        return True, "ready"


def settings_public() -> bool:
    return get_settings().public_mode


def _expand(value: str) -> str:
    value = value.replace("{python}", sys.executable).replace("{project}", str(PROJECT_ROOT).replace("\\", "/"))
    return _ENV.sub(lambda m: os.environ.get(m.group(1), ""), value)


def load_servers() -> dict[str, ServerConfig]:
    data = get_settings().mcp_servers
    defaults = data.get("defaults", {})
    servers = {}
    for name, cfg in (data.get("servers") or {}).items():
        transport = cfg.get("transport", "stdio")
        if transport not in TRANSPORTS:
            raise ConfigError(f"MCP server '{name}': transport must be one of {TRANSPORTS}")
        known = ServerConfig.__dataclass_fields__
        servers[name] = ServerConfig(name=name, connect_timeout=defaults.get("connect_timeout", 30),
                                     **{k: v for k, v in cfg.items() if k in known and k != "name"})
    return servers


def connection_parameters(server: ServerConfig):
    """Build what MCPClient expects: StdioServerParameters for stdio, a dict for HTTP transports."""
    if server.missing_env():
        raise MissingCredentialsError(f"MCP server '{server.name}' needs: {', '.join(server.missing_env())}")
    if server.transport == "stdio":
        from mcp import StdioServerParameters

        env = {**os.environ, **{k: _expand(v) for k, v in server.env.items()}}
        env.setdefault("PYTHONIOENCODING", "utf-8")
        return StdioServerParameters(command=_expand(server.command), args=[_expand(a) for a in server.args], env=env)
    params = {"url": _expand(server.url), "transport": server.transport}
    if server.headers:
        params["headers"] = {k: _expand(v) for k, v in server.headers.items()}
    return params
