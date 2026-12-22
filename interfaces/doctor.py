"""`python main.py --doctor`: checks the environment and explains what works and what is missing."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version

from config.settings import get_settings

DEPENDENCY_GROUPS = {
    "core": ["smolagents", "requests", "yaml", "dotenv", "bs4", "lxml", "markdownify"],
    "internet": ["ddgs", "feedparser", "tzdata"],
    "documents": ["pypdf", "markitdown", "openpyxl"],
    "data": ["pandas", "numpy", "matplotlib", "scipy", "tabulate"],
    "vision": ["PIL", "pytesseract"],
    "ml": ["torch", "transformers", "sentence_transformers"],
    "mcp": ["mcp", "mcpadapt", "mcp_server_time"],
    "applications": ["googleapiclient", "google_auth_oauthlib", "sqlalchemy"],
    "ui": ["gradio"],
    "dev": ["pytest"],
}
PROVIDER_KEYS = {
    "Hugging Face (models, Hub limits)": "HF_TOKEN", "OpenAI": "OPENAI_API_KEY", "Anthropic": "ANTHROPIC_API_KEY",
    "Gemini": "GEMINI_API_KEY", "GitHub (higher rate limit, app tools)": "GITHUB_TOKEN",
    "Semantic Scholar (higher rate limit)": "S2_API_KEY", "OpenAlex (higher limit)": "OPENALEX_API_KEY",
    "Unpaywall (open-access PDFs)": "UNPAYWALL_EMAIL", "NCBI PubMed (higher limit)": "NCBI_API_KEY",
    "Tavily search": "TAVILY_API_KEY", "Firecrawl": "FIRECRAWL_API_KEY", "SearXNG instance": "SEARXNG_URL",
    "Notion": "NOTION_TOKEN", "Slack": "SLACK_BOT_TOKEN", "Discord webhook": "DISCORD_WEBHOOK_URL",
    "SQL database": "DATABASE_URL", "Local vision model (Ollama)": "VLM_MODEL",
}


def _ver(module: str) -> str | None:
    if importlib.util.find_spec(module) is None:
        return None
    dist = {"yaml": "PyYAML", "dotenv": "python-dotenv", "bs4": "beautifulsoup4", "PIL": "pillow",
            "googleapiclient": "google-api-python-client", "google_auth_oauthlib": "google-auth-oauthlib",
            "mcp_server_time": "mcp-server-time", "sentence_transformers": "sentence-transformers"}.get(module, module)
    try:
        return version(dist)
    except PackageNotFoundError:
        return "installed"


def run_doctor(registry=None, mcp=None) -> int:
    from agents.model_factory import list_models
    from core.tool_registry import ToolRegistry

    ok_mark, bad_mark, warn_mark = "[ok]", "[--]", "[!!]"
    problems = 0
    settings = get_settings()
    print(f"Python {sys.version.split()[0]} at {sys.executable}")
    if sys.version_info < (3, 10):
        print(f"{bad_mark} Python 3.10+ is required by smolagents")
        problems += 1
    in_venv = sys.prefix != sys.base_prefix
    print(f"{ok_mark if in_venv else warn_mark} virtual environment: {sys.prefix if in_venv else 'NOT in a venv'}")
    print(f"Public mode: {settings.public_mode}   Hugging Face Space: {settings.on_hf_space}")

    print("\nDependencies")
    for group, modules in DEPENDENCY_GROUPS.items():
        parts = []
        for m in modules:
            v = _ver(m)
            parts.append(f"{m} {v}" if v else f"{m} MISSING")
        missing = [m for m in modules if not _ver(m)]
        mark = ok_mark if not missing else (bad_mark if group == "core" else warn_mark)
        if group == "core" and missing:
            problems += 1
        print(f"{mark} {group:<13} " + ", ".join(parts))

    print("\nModels")
    for m in list_models():
        print(f"{ok_mark if m['ready'] else bad_mark} {m['name']:<26} {m['provider']:<17} {m['status']}"
              f"{'  (default)' if m['default'] else ''}")
    if not any(m["ready"] for m in list_models()):
        print(f"{warn_mark} No model is ready: start Ollama (`ollama serve`) and pull the default model, or set a provider key.")

    print("\nAPI providers (optional; most tools are keyless)")
    for label, env in PROVIDER_KEYS.items():
        print(f"{ok_mark if os.environ.get(env) else '[  ]'} {label:<40} {env}")

    registry = registry or ToolRegistry.default()
    print("\nNative tools")
    groups = registry.by_category()
    for cat, specs in groups.items():
        if cat == "meta" or not specs:
            continue
        usable = [s for s in specs if s.enabled and s.available]
        print(f"{ok_mark if usable else '[  ]'} {cat:<13} {len(usable)}/{len(specs)} usable")
        for s in specs:
            ok, why = s.availability()
            if not ok:
                print(f"       - {s.name}: {', '.join(why)}")
    if registry.import_errors:
        problems += 1
        for mod, err in registry.import_errors.items():
            print(f"{bad_mark} could not import {mod}: {err}")

    print("\nMCP servers (nothing is started by --doctor)")
    try:
        from mcp_integration.manager import MCPManager

        mcp = mcp or MCPManager()
        for s in mcp.status():
            print(f"{ok_mark if s['ready'] else '[  ]'} {s['name']:<17} {s['transport']:<16} {s['status']}")
    except Exception as e:
        problems += 1
        print(f"{bad_mark} MCP configuration error: {e}")

    print("\nGPU")
    if shutil.which("nvidia-smi"):
        from tools.local.ml_utils import inspect_gpu

        print("  " + str(inspect_gpu()).replace("\n", "\n  "))
    else:
        print("[  ] nvidia-smi not found (no NVIDIA GPU or driver)")
    torch_v = _ver("torch")
    if torch_v:
        import torch

        print(f"{ok_mark if torch.cuda.is_available() else warn_mark} torch {torch_v}, CUDA available: "
              f"{torch.cuda.is_available()}")
    else:
        print("[  ] PyTorch not installed in this venv (optional; see docs/model_configuration.md)")

    print("\nConfiguration")
    try:
        for name in settings.agents.get("profiles", {}):
            prof = settings.profile(name)
            unknown = [t for t in prof.get("always", []) if t not in registry]
            print(f"{ok_mark if not unknown else bad_mark} profile {name:<16}"
                  f"{' unknown tools: ' + ', '.join(unknown) if unknown else ''}")
            problems += bool(unknown)
        settings.model_config()
    except Exception as e:
        problems += 1
        print(f"{bad_mark} {e}")
    print(f"\n{'No blocking problems found.' if not problems else f'{problems} problem(s) need attention.'}")
    return 1 if problems else 0
