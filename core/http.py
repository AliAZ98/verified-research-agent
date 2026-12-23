"""One HTTP helper for every API tool: timeouts, bounded retries, rate-limit handling and a small disk cache.

Use `get_json(url, params=...)` or `get_text(url)` in tools instead of calling `requests` directly. You then get:

- a timeout on every request (tools.yaml -> http.timeout)
- retries with exponential backoff on timeouts, connection errors, HTTP 429 and 5xx (http.retries, http.backoff). Only GET
  requests: a POST that got no clear refusal may have worked (an issue, a message), so it is not sent a second time
- `Retry-After` honoured on 429 up to 30 seconds, or up to 60 while the run has plenty of time left. A server that asks for more, or that still refuses after the last try, is
  not asked again for a while: its next calls fail at once, so the agent can use another source
- waits end when the user presses Stop or the run's time budget is used up (RunContext.wait)
- clear exceptions from core/exceptions.py instead of raw requests errors
- caching of successful GET responses in cache/http_cache.sqlite for `cache_ttl` seconds; requests that carry
  credentials (an Authorization header or a key in the URL) are never cached
- no access to localhost or private addresses (checked for every redirect too), because the agent and web pages choose
  URLs; services from your own configuration, such as SearXNG, pass allow_private=True
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import re
import socket
import sqlite3
import threading
import time
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlsplit

import requests

from core.db import connect as db_connect
from config.settings import get_settings
from core.exceptions import InvalidResponseError, ProviderUnavailableError, RateLimitError, ToolError
from core.observation import current_run

log = logging.getLogger("agent.http")


class PrivateAddressError(ToolError):
    """The URL points at this computer or its local network."""


def _check_public(url: str) -> None:
    settings = get_settings()
    if settings.permissions.get("network", {}).get("allow_private_addresses") and not settings.public_mode:
        return
    host = urlsplit(url).hostname or ""
    try:
        found = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except (OSError, UnicodeError):
        return  # unknown host: the request itself reports that
    for address in found:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if not ip.is_global:
            raise PrivateAddressError(f"{host} is a private or local address ({ip}), which web tools may not open "
                                      "(permissions.yaml -> network.allow_private_addresses).")


class _PublicOnlyAdapter(requests.adapters.HTTPAdapter):
    def send(self, request, *args, **kwargs):  # called for the first request and for every redirect
        _check_public(request.url)
        return super().send(request, *args, **kwargs)


_session = requests.Session()
_session.mount("https://", _PublicOnlyAdapter())
_session.mount("http://", _PublicOnlyAdapter())
_local_session = requests.Session()  # for services named in the configuration
_cache_lock = threading.Lock()
MAX_WAIT = 60  # seconds to wait for a rate limit; more than SHORT_WAIT only while the run has plenty of time left
SHORT_WAIT = 30
PAUSE, MAX_PAUSE = 60, 600  # how long a server that keeps refusing is left alone, at least and at most
_paused: dict[str, float] = {}  # host -> time.time() when it may be asked again; shared by all sessions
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


def _error_text(response: requests.Response) -> str:
    """The server's message; of an HTML page only the title."""
    text = response.text
    if not re.search(r"<(!doctype\s+html|html|head|body)\b", text[:2000], re.I):
        return text[:300]
    title = re.search(r"<title[^>]*>(.*?)</title>", text, re.I | re.S)
    return " ".join(title.group(1).split())[:200] if title else "an HTML error page"


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()


def _worth_waiting(wait: float, remaining: float) -> bool:
    """A long wait may use at most a quarter of the time that the run has left."""
    return wait <= SHORT_WAIT or wait <= min(MAX_WAIT, remaining / 4)


def _retry_after(response: requests.Response, default: float) -> float:
    """Seconds that the server asks to wait: a number, or a date."""
    value = response.headers.get("Retry-After") or ""
    try:
        return max(1.0, float(value))
    except ValueError:
        try:
            return max(1.0, parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError):
            return default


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
    allow_private: bool = False,
) -> requests.Response:
    """Send a request with retries. Raises ProviderUnavailableError, RateLimitError or ToolError on failure."""
    cfg = _http_settings()
    timeout = timeout or cfg.get("timeout", 20)
    attempts = max(1, (retries if retries is not None else cfg.get("retries", 3)))
    backoff = float(cfg.get("backoff", 1.5))
    headers = {"User-Agent": cfg.get("user_agent", "verified-research-agent/0.1"), **(headers or {})}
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

    run, reading = current_run(), method.upper() == "GET"
    if (pause := _paused.get(_host(url), 0) - time.time()) > 0:
        raise RateLimitError(f"{provider} is rate-limiting requests and is not asked again for {pause:.0f} seconds. Use another "
                             "source, or configure an API key for it.")
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        if reading:  # a write is neither refused nor cut short: a person may have approved it after the run ended
            if run.is_over():
                raise last_error or ToolError("the run was stopped or its time is up")
            timeout = max(1.0, min(timeout, run.remaining()))
        try:
            session = _local_session if allow_private else _session
            response = session.request(method, url, params=params, headers=headers, json=json_body, data=data,
                                       timeout=timeout)
        except (requests.Timeout, requests.ConnectionError) as e:
            last_error = ProviderUnavailableError(f"{provider} did not answer ({type(e).__name__})")
            log.warning("http attempt %s/%s failed: %s %s", attempt, attempts, provider, type(e).__name__)
            if not reading and not isinstance(e, requests.ConnectTimeout):
                break                                # it may have arrived
        else:
            if response.status_code == 429:
                wait = _retry_after(response, backoff * 2 ** attempt)
                last_error = RateLimitError(f"{provider} is rate-limiting requests (HTTP 429). Try again later "
                                            f"or configure an API key for it.")
                again = attempt < attempts and _worth_waiting(wait, run.remaining())
                log.warning("rate limited by %s for %.1fs%s", provider, wait, "" if again else ", giving up")
                if not again:
                    _paused[_host(response.url or url)] = time.time() + min(max(wait, PAUSE), MAX_PAUSE)
                if not again or not run.wait(wait):
                    break
                continue
            if response.status_code >= 500:
                last_error = ProviderUnavailableError(f"{provider} returned HTTP {response.status_code}")
                if not reading:
                    break
            elif response.status_code == 404:
                raise ToolError(f"{provider}: not found (HTTP 404) for {response.url}")
            elif response.status_code == 403 and response.headers.get("X-RateLimit-Remaining") == "0":
                raise RateLimitError(f"{provider} rate limit reached (HTTP 403, X-RateLimit-Remaining 0); wait or set "
                                     f"its API key (GitHub: GITHUB_TOKEN).")
            elif response.status_code == 401:
                raise ToolError(f"{provider} refused the request (HTTP 401); a key or permission may be missing")
            elif response.status_code == 403:
                site = (response.url or url).split("/")[2]  # after redirects: the publisher, not doi.org
                raise ToolError(f"{provider} refused the request (HTTP 403): {site} blocks automated access or needs "
                                f"a login or key. Do not try {site} again; look for an open-access copy (arXiv, "
                                f"PubMed Central, a repository) or use the abstract.")
            elif response.status_code >= 400:
                raise ToolError(f"{provider} rejected the request (HTTP {response.status_code}): "
                                f"{_error_text(response)}")
            else:
                if cacheable:
                    with _cache_lock, _cache_db() as db:
                        db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?)",
                                   (key, time.time(), response.content, response.status_code))
                return response
        if attempt < attempts and not run.wait(backoff * 2 ** (attempt - 1)):
            break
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
