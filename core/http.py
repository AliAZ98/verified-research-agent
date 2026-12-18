"""One HTTP helper for every API tool: timeouts, bounded retries, rate-limit handling and a small disk cache.

Use `get_json(url, params=...)` or `get_text(url)` in tools instead of calling `requests` directly. You then get:

- a timeout on every request (tools.yaml -> http.timeout)
- retries with exponential backoff on timeouts, connection errors, HTTP 429 and 5xx (http.retries, http.backoff)
- `Retry-After` honoured on 429 (capped at 30 seconds)
- clear exceptions from core/exceptions.py instead of raw requests errors
- caching of successful GET responses in cache/http_cache.sqlite for `cache_ttl` seconds; requests that carry
  credentials (an Authorization header or a key in the URL) are never cached
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from typing import Any

import requests

from core.db import connect as db_connect
from config.settings import get_settings
from core.exceptions import InvalidResponseError, ProviderUnavailableError, RateLimitError, ToolError

log = logging.getLogger("agent.http")

_session = requests.Session()
_cache_lock = threading.Lock()
_SECRET_PARAM_HINTS = ("key", "token", "secret", "password", "auth")


def _http_settings() -> dict:
    return get_settings().tools.get("http", {})


def _cache_path():
    return get_settings().cache_dir / "http_cache.sqlite"


def _cache_db() -> sqlite3.Connection:
    db = db_connect(_cache_path(), timeout=10)
    db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, stored REAL, body BLOB, status INTEGER)")
    return db


def _cache_key(url: str, params: dict | None, accept: str) -> str:
    raw = json.dumps([url, sorted((params or {}).items()), accept], default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def _has_secret(url: str, params: dict | None, headers: dict | None) -> bool:
    if headers and any(h.lower() in {"authorization", "x-api-key", "api-key"} for h in headers):
        return True
    names = [k.lower() for k in (params or {})]
    query = url.lower().split("?", 1)[1] if "?" in url else ""
    names += [part.split("=", 1)[0] for part in query.split("&") if "=" in part]
    return any(hint in name for name in names for hint in _SECRET_PARAM_HINTS)


def clear_cache() -> None:
    with _cache_lock, _cache_db() as db:
        db.execute("DELETE FROM cache")


def request(
    method: str,
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    json_body: Any = None,
    data: Any = None,
    timeout: float | None = None,
    retries: int | None = None,
    cache_ttl: int | None = None,
    provider: str = "",
) -> requests.Response:
    """Send a request with retries. Raises ProviderUnavailableError, RateLimitError or ToolError on failure."""
    cfg = _http_settings()
    timeout = timeout or cfg.get("timeout", 20)
    attempts = max(1, (retries if retries is not None else cfg.get("retries", 3)))
    backoff = float(cfg.get("backoff", 1.5))
    headers = {"User-Agent": cfg.get("user_agent", "smolagents-dev-env/0.1"), **(headers or {})}
    provider = provider or url.split("/")[2]
    params = {k: v for k, v in (params or {}).items() if v is not None}

    ttl = cfg.get("cache_ttl_seconds", 3600) if cache_ttl is None else cache_ttl
    cacheable = method.upper() == "GET" and ttl > 0 and not _has_secret(url, params, headers)
    key = _cache_key(url, params, headers.get("Accept", "")) if cacheable else ""
    if cacheable:
        with _cache_lock, _cache_db() as db:
            row = db.execute("SELECT stored, body, status FROM cache WHERE key=?", (key,)).fetchone()
        if row and time.time() - row[0] < ttl:
            response = requests.Response()
            response.status_code, response._content, response.url = row[2], row[1], url
            response.headers["X-From-Cache"] = "1"
            response.encoding = "utf-8"
            return response

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = _session.request(method, url, params=params, headers=headers, json=json_body, data=data,
                                        timeout=timeout)
        except (requests.Timeout, requests.ConnectionError) as e:
            last_error = ProviderUnavailableError(f"{provider} did not answer ({type(e).__name__})")
            log.warning("http attempt %s/%s failed: %s %s", attempt, attempts, provider, type(e).__name__)
        else:
            if response.status_code == 429:
                wait = min(float(response.headers.get("Retry-After", backoff * 2 ** attempt) or 1), 30)
                last_error = RateLimitError(f"{provider} is rate-limiting requests (HTTP 429). Try again later "
                                            f"or configure an API key for it.")
                log.warning("rate limited by %s, waiting %.1fs", provider, wait)
                if attempt < attempts:
                    time.sleep(wait)
                continue
            if response.status_code >= 500:
                last_error = ProviderUnavailableError(f"{provider} returned HTTP {response.status_code}")
            elif response.status_code == 404:
                raise ToolError(f"{provider}: not found (HTTP 404) for {response.url}")
            elif response.status_code == 403 and response.headers.get("X-RateLimit-Remaining") == "0":
                raise RateLimitError(f"{provider} rate limit reached (HTTP 403, X-RateLimit-Remaining 0); wait or set "
                                     f"its API key (GitHub: GITHUB_TOKEN).")
            elif response.status_code in (401, 403):
                raise ToolError(f"{provider} refused the request (HTTP {response.status_code}); "
                                f"a key or permission may be missing")
            elif response.status_code >= 400:
                raise ToolError(f"{provider} rejected the request (HTTP {response.status_code}): "
                                f"{response.text[:300]}")
            else:
                if cacheable:
                    with _cache_lock, _cache_db() as db:
                        db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?)",
                                   (key, time.time(), response.content, response.status_code))
                return response
        if attempt < attempts:
            time.sleep(backoff * 2 ** (attempt - 1))
    raise last_error or ProviderUnavailableError(f"{provider} failed")


def get_json(url: str, **kwargs) -> Any:
    response = request("GET", url, **kwargs)
    try:
        return response.json()
    except ValueError as e:
        raise InvalidResponseError(f"{kwargs.get('provider') or url.split('/')[2]} did not return JSON") from e


def get_text(url: str, **kwargs) -> str:
    return request("GET", url, **kwargs).text


def post_json(url: str, json_body: Any, **kwargs) -> Any:
    response = request("POST", url, json_body=json_body, cache_ttl=0, **kwargs)
    try:
        return response.json()
    except ValueError as e:
        raise InvalidResponseError(f"{url.split('/')[2]} did not return JSON") from e
