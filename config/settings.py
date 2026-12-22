"""Loads the project configuration.

Configuration comes from three places, in this order (later wins):
1. The YAML files in this folder (agents.yaml, models.yaml, tools.yaml, permissions.yaml, mcp_servers.yaml).
2. A `.env` file in the project root (secrets and machine-specific values; never committed).
3. Environment variables, for the few settings listed in `ENV_OVERRIDES`.

Everything else in the project asks `get_settings()` instead of reading files or environment variables itself, so
there is a single place to look when you want to know where a value comes from.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
PROMPTS_DIR = PROJECT_ROOT / "prompts"

# Environment variable -> (yaml file, dotted key). Lets you switch model or profile without editing files.
ENV_OVERRIDES = {
    "AGENT_MODEL": ("models", "default"),
    "AGENT_PROFILE": ("agents", "default_profile"),
    "AGENT_MAX_STEPS": ("agents", "max_steps"),
    "AGENT_SELECTION_MODE": ("tools", "selection.mode"),
    "AGENT_PUBLIC_MODE": ("permissions", "public_mode"),
    "AGENT_ALLOW_PYTHON_TOOL": ("permissions", "execution.allow_python_tool"),
    "AGENT_LOG_LEVEL": ("agents", "log_level"),
}


def _load_yaml(name: str) -> dict:
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _set_dotted(data: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    for key in keys[:-1]:
        data = data.setdefault(key, {})
    data[keys[-1]] = value


def _coerce(value: str) -> Any:
    """Turn '12' into 12 and 'true' into True, so env overrides have the same types as YAML values."""
    low = value.strip().lower()
    if low in {"true", "yes", "1", "on"}:
        return True
    if low in {"false", "no", "0", "off"}:
        return False
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def load_dotenv_file() -> None:
    """Load `.env` if python-dotenv is installed. Existing environment variables are never overwritten."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass
class Settings:
    agents: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    tools: dict = field(default_factory=dict)
    permissions: dict = field(default_factory=dict)
    mcp_servers: dict = field(default_factory=dict)

    # Folders the project writes to. They are created on first use.
    workspace_dir: Path = PROJECT_ROOT / "workspace"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    cache_dir: Path = PROJECT_ROOT / "cache"
    logs_dir: Path = PROJECT_ROOT / "logs"

    @property
    def on_hf_space(self) -> bool:
        """Hugging Face Spaces sets SPACE_ID. On a Space, the app is public, so risky tools are switched off."""
        return bool(os.environ.get("SPACE_ID"))

    @property
    def public_mode(self) -> bool:
        return bool(self.permissions.get("public_mode")) or self.on_hf_space

    @property
    def max_steps(self) -> int:
        return int(self.agents.get("max_steps", 10))

    def profile(self, name: str | None = None) -> dict:
        profiles = self.agents.get("profiles", {})
        name = name or self.agents.get("default_profile", "general")
        if name not in profiles:
            raise KeyError(f"Unknown profile '{name}'. Known profiles: {', '.join(profiles)}")
        return {"name": name, **profiles[name]}

    def model_config(self, name: str | None = None) -> dict:
        catalog = self.models.get("models", {})
        name = name or self.models.get("default")
        if name not in catalog:
            raise KeyError(f"Unknown model '{name}'. Known models: {', '.join(catalog)}")
        return {"name": name, **self.models.get("defaults", {}), **catalog[name]}

    def ensure_dirs(self) -> None:
        for path in (self.workspace_dir, self.outputs_dir, self.cache_dir, self.logs_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv_file()
    data = {name: _load_yaml(name) for name in ("agents", "models", "tools", "permissions", "mcp_servers")}
    for env_name, (file, dotted) in ENV_OVERRIDES.items():
        if os.environ.get(env_name):
            _set_dotted(data[file], dotted, _coerce(os.environ[env_name]))
    settings = Settings(**data)
    paths = data["permissions"].get("paths", {})
    for attr in ("workspace_dir", "outputs_dir", "cache_dir", "logs_dir"):
        if paths.get(attr):
            value = Path(os.path.expandvars(os.path.expanduser(paths[attr])))
            setattr(settings, attr, value if value.is_absolute() else PROJECT_ROOT / value)
    settings.ensure_dirs()
    return settings


def reload_settings() -> Settings:
    """Read the YAML files again, for example after editing them while the UI is running."""
    get_settings.cache_clear()
    return get_settings()
