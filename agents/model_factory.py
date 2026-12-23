"""Builds a smolagents model object from config/models.yaml, so agent code never names a provider.

    model = create_model()                       # the default model
    model = create_model("hf-qwen2.5-coder-32b") # another entry from models.yaml
    model = create_model(overrides={"temperature": 0.7})

Supported providers and the smolagents class each one uses are listed in models.yaml. Keys are read from the
environment variable named by `api_key_env`; they are never stored in config files.
"""

from __future__ import annotations

import copy
import importlib.util
import ipaddress
import os
import shutil
from urllib.parse import urlsplit

import requests

from config.settings import get_settings
from core.exceptions import ConfigError, MissingCredentialsError, MissingDependencyError

PROVIDERS = {
    "ollama": "OpenAIModel (Ollama's OpenAI-compatible API, local)",
    "openai_compatible": "OpenAIModel (any OpenAI-compatible server)",
    "vllm": "OpenAIModel (vLLM's OpenAI-compatible server)",
    "hf_inference": "InferenceClientModel (Hugging Face Inference Providers)",
    "openai": "OpenAIModel (api.openai.com)",
    "anthropic": "LiteLLMModel (Anthropic)",
    "gemini": "OpenAIModel (Gemini's OpenAI-compatible endpoint)",
    "transformers": "TransformersModel (weights loaded in this process)",
}
LOCAL_PROVIDERS = {"ollama", "openai_compatible", "vllm", "transformers"}


def _key(cfg: dict, required: bool) -> str | None:
    env = cfg.get("api_key_env")
    value = os.environ.get(env) if env else None
    if required and not value:
        raise MissingCredentialsError(f"Model '{cfg['name']}' needs the environment variable {env}. "
                                      f"Put it in .env (see .env.example).")
    return value


def create_model(name: str | None = None, overrides: dict | None = None):
    """Create the smolagents model for a models.yaml entry."""
    cfg = {**get_settings().model_config(name), **(overrides or {})}
    model = _build_model(cfg)
    model.agent_config = cfg  # read by context_length() and VerifiedCodeAgent
    return model


def runs_locally(model) -> bool:
    """Is this model on this computer or in its network, so that an extra call costs nothing? An OpenAI-compatible server
    can also be a paid service, so the address decides; Ollama's cloud models have names that end in "cloud"."""
    cfg = getattr(model, "agent_config", None) or {}
    if cfg.get("provider") not in LOCAL_PROVIDERS or str(cfg.get("model_id", "")).endswith("cloud"):
        return False
    host = urlsplit(cfg.get("api_base") or "http://localhost").hostname or ""
    try:
        return not ipaddress.ip_address(host).is_global
    except ValueError:
        return "." not in host or host.endswith((".local", ".localhost", ".internal"))


def with_limits(model, timeout: float | None = None, **kwargs):
    """A copy of the model that sends a request once, without the client's own retries, with other generation settings.
    The model itself, which other sessions may use, stays as it is. (`generate(max_tokens=...)` would do nothing:
    smolagents lets the model's own settings win.)"""
    limited = copy.copy(model)
    limited.kwargs = {**getattr(model, "kwargs", {}), **kwargs}
    client = getattr(model, "client", None)
    if hasattr(client, "with_options"):
        limited.client = client.with_options(max_retries=0, **({"timeout": timeout} if timeout else {}))
    return limited


def context_length(model) -> int | None:
    """Tokens one request may use, prompt and reply together. For Ollama the loaded model's real value, otherwise
    `context_length` from models.yaml. None = unknown."""
    cfg = getattr(model, "agent_config", None) or {}
    if cfg.get("provider") == "ollama":
        try:
            base = (cfg.get("api_base") or "http://127.0.0.1:11434/v1").rstrip("/").removesuffix("/v1")
            for m in requests.get(f"{base}/api/ps", timeout=2).json().get("models", []):
                if m.get("name", "").removesuffix(":latest") == cfg["model_id"].removesuffix(":latest"):
                    return int(m["context_length"])
        except Exception:  # not reachable, or an Ollama version without this field: use the configured value
            pass
    return cfg.get("context_length")


def _build_model(cfg: dict):
    provider = cfg.get("provider")
    common = {"model_id": cfg["model_id"]}
    gen = {k: cfg[k] for k in ("temperature", "max_tokens") if cfg.get(k) is not None}

    if provider in ("ollama", "openai_compatible", "vllm"):
        from smolagents import OpenAIModel

        base = cfg.get("api_base") or {"ollama": "http://127.0.0.1:11434/v1",
                                       "vllm": "http://127.0.0.1:8000/v1"}.get(provider)
        if not base:
            raise ConfigError(f"Model '{cfg['name']}' needs api_base")
        key = _key(cfg, required=False) or "not-needed"  # local servers ignore the key, the client requires one
        return OpenAIModel(api_base=base, api_key=key, client_kwargs={"timeout": cfg.get("timeout", 180)},
                           **common, **gen)

    if provider == "openai":
        from smolagents import OpenAIModel

        return OpenAIModel(api_key=_key(cfg, True), api_base=cfg.get("api_base"),
                           client_kwargs={"timeout": cfg.get("timeout", 180)}, **common, **gen)

    if provider == "gemini":
        from smolagents import OpenAIModel

        return OpenAIModel(api_key=_key(cfg, True), api_base=cfg["api_base"],
                           client_kwargs={"timeout": cfg.get("timeout", 180)}, **common, **gen)

    if provider == "hf_inference":
        from smolagents import InferenceClientModel

        return InferenceClientModel(token=_key(cfg, False), provider=cfg.get("hf_provider"),
                                    timeout=cfg.get("timeout", 180), **common, **gen)

    if provider == "anthropic":
        if importlib.util.find_spec("litellm") is None:
            raise MissingDependencyError("The anthropic provider uses LiteLLM: pip install litellm")
        from smolagents import LiteLLMModel

        _key(cfg, True)  # LiteLLM reads ANTHROPIC_API_KEY itself; check it early for a clear error
        return LiteLLMModel(model_id=f"anthropic/{cfg['model_id']}", timeout=cfg.get("timeout", 180), **gen)

    if provider == "transformers":
        if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("torch") is None:
            raise MissingDependencyError("The transformers provider needs: pip install transformers accelerate torch")
        from smolagents import TransformersModel

        return TransformersModel(model_id=cfg["model_id"], max_new_tokens=cfg.get("max_tokens", 2048),
                                 device_map=cfg.get("device_map", "auto"))

    raise ConfigError(f"Unknown provider '{provider}' for model '{cfg['name']}'. Known: {', '.join(PROVIDERS)}")


def check_model(name: str) -> tuple[bool, str]:
    """Is this model usable right now? Cheap checks only (no generation): server reachable, key present."""
    try:
        cfg = get_settings().model_config(name)
    except KeyError as e:
        return False, str(e)
    provider = cfg.get("provider")
    if provider in ("ollama", "openai_compatible", "vllm"):
        base = cfg.get("api_base", "").rstrip("/")
        try:
            r = requests.get(f"{base}/models", timeout=3)
            r.raise_for_status()
            ids = [m.get("id") for m in r.json().get("data", [])]
        except Exception as e:
            return False, f"server at {base} not reachable ({type(e).__name__})"
        if provider == "ollama" and cfg["model_id"] not in ids and f"{cfg['model_id']}:latest" not in ids:
            return False, f"Ollama is running but has no model '{cfg['model_id']}' (ollama pull {cfg['model_id']})"
        return True, f"server reachable at {base}"
    if provider == "transformers":
        ok = importlib.util.find_spec("transformers") is not None
        return ok, "transformers installed" if ok else "pip install transformers accelerate"
    if provider == "anthropic" and importlib.util.find_spec("litellm") is None:
        return False, "pip install litellm"
    env = cfg.get("api_key_env")
    if env and not os.environ.get(env):
        return False, f"{env} not set"
    return True, f"{env or 'no key needed'} set"


def list_models() -> list[dict]:
    settings = get_settings()
    out = []
    for name, cfg in settings.models.get("models", {}).items():
        ok, status = check_model(name)
        out.append({"name": name, "provider": cfg.get("provider"), "model_id": cfg.get("model_id"),
                    "local": cfg.get("provider") in LOCAL_PROVIDERS, "ready": ok, "status": status,
                    "default": name == settings.models.get("default"), "description": cfg.get("description", "")})
    return out


def ollama_available() -> bool:
    return shutil.which("ollama") is not None or check_model("ollama-qwen3.5-9b")[0]
