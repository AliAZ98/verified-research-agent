"""Structured logging with secret redaction.

`setup_logging()` sends two streams:
- the console: short human-readable lines
- logs/agent.jsonl: one JSON object per line (requests, tool selection, tool calls with duration, errors, sources,
  token usage, model, estimated cost). Read it with pandas: pd.read_json("logs/agent.jsonl", lines=True)

Every message passes through `redact()`, which removes the values of environment variables whose names look like
secrets (…KEY, …TOKEN, …SECRET, …PASSWORD) and strings that look like common API keys. Log files older than
`retention_days` (agents.yaml -> logging.retention_days, default 30) are deleted at start-up.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from logging.handlers import RotatingFileHandler

from config.settings import get_settings

# PAT (personal access token) only where the word ends: GITHUB_PAT and GITHUBPAT, but not PATH, pattern or path_or_url.
# Also patValue and gitlabPatForCi, where the next word starts with a capital.
_SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIALS|(?<!COM)PATS?(?![A-Z])|PAT_?VALUE"
                         r"|(?-i:(?<![A-Za-z])pats?(?=[A-Z])|Pats?(?![a-z]))", re.I)
_KEY_PATTERNS = [
    re.compile(p)
    for p in (
        r"sk-[A-Za-z0-9_\-]{16,}",          # OpenAI / Anthropic style
        r"hf_[A-Za-z0-9]{20,}",             # Hugging Face
        r"gh[pousr]_[A-Za-z0-9]{20,}",      # GitHub tokens
        r"github_pat_[A-Za-z0-9_]{20,}",
        r"AIza[0-9A-Za-z_\-]{30,}",         # Google API keys
        r"xox[abpors]-[A-Za-z0-9\-]{10,}",  # Slack
        r"ya29\.[0-9A-Za-z_\-]{20,}",       # Google OAuth access tokens
        r"(?i)(api[_-]?key|token|secret|password)=([^&\s\"']{6,})",
    )
]


def _secret_values() -> list[str]:
    return [v for k, v in os.environ.items() if _SECRET_ENV.search(k) and v and len(v) >= 6]


def redact(text: str) -> str:
    """Replace anything that looks like a credential with [REDACTED]."""
    if not isinstance(text, str) or not text:
        return text
    for value in _secret_values():
        text = text.replace(value, "[REDACTED]")
    for pattern in _KEY_PATTERNS:
        text = pattern.sub(lambda m: (m.group(1) + "=[REDACTED]") if m.re.groups >= 2 else "[REDACTED]", text)
    return text


_COUNT_KEY = re.compile(r"(input|output|total)_tokens$|_count$", re.I)  # numbers, not secrets


def redact_obj(obj):
    """Redact strings inside dicts and lists (for structured log records and stored arguments)."""
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: ("[REDACTED]" if _SECRET_ENV.search(str(k)) and not _COUNT_KEY.search(str(k)) else redact_obj(v))
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_obj(v) for v in obj]
    return obj


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(str(record.msg))
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(redact(a) if isinstance(a, str) else a for a in record.args)
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "data", None)
        if extra:
            entry["data"] = redact_obj(extra)
        return json.dumps(entry, ensure_ascii=False, default=str)


_configured = False


def setup_logging(level: str | None = None) -> None:
    global _configured
    if _configured:
        return
    settings = get_settings()
    level = (level or settings.agents.get("log_level", "INFO")).upper()
    root = logging.getLogger("agent")
    root.setLevel(level)
    root.propagate = False

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    console.setLevel("WARNING")  # the CLI shows progress itself; the console only gets problems
    file = RotatingFileHandler(settings.logs_dir / "agent.jsonl", maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    file.setFormatter(JsonFormatter())
    for handler in (console, file):
        handler.addFilter(RedactingFilter())
        root.addHandler(handler)

    retention = int(settings.agents.get("logging", {}).get("retention_days", 30))
    cutoff = time.time() - retention * 86400
    for old in settings.logs_dir.glob("*.jsonl*"):
        if old.stat().st_mtime < cutoff:
            old.unlink(missing_ok=True)
    _configured = True


def log_event(name: str, **data) -> None:
    """Write a structured record, e.g. log_event("tool_finished", tool="web_search", seconds=1.2)."""
    logging.getLogger("agent.events").info(name, extra={"data": data})
