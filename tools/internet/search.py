"""Web search with provider fallback: DDGS -> SearXNG -> Tavily -> Firecrawl (order in tools.yaml -> search.providers).

- DDGS (the `ddgs` package, keyless) queries several engines; it can be blocked or return nothing at random, so the
  first provider is retried with another backend before moving on.
- SearXNG needs your own instance (SEARXNG_URL) with the JSON format enabled. Pattern from agno's searxng.py.
- Tavily (TAVILY_API_KEY) and Firecrawl (FIRECRAWL_API_KEY) are optional paid providers with free tiers.

Every result is registered as a *snippet* source: a search result is not a verified fact until the page is read.
"""

from __future__ import annotations

import logging
import os

from config.settings import get_settings
from core import http
from core.exceptions import EmptyResultError, ProviderUnavailableError
from core.observation import ToolResult, cite, current_run
from core.tool_registry import agent_tool
from tools._util import clamp, clean, domain, is_block_title

log = logging.getLogger("agent.tools.search")


def _ddgs(query: str, n: int, region: str, timelimit: str | None) -> list[dict]:
    from ddgs import DDGS

    last = None
    for attempt, backend in enumerate(("auto", "bing,yahoo,mojeek", "duckduckgo,brave,google")):  # engines fail at random
        if attempt and not current_run().wait(1):
            break
        try:
            found = DDGS(timeout=15).text(query, region=region, max_results=n, backend=backend, timelimit=timelimit)
            results = [{"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")}
                       for r in found if str(r.get("href", "")).startswith("http")]
            if results:
                return results
        except Exception as e:  # ddgs raises its own exception types, also for "no results"
            last = e
    if last:
        raise ProviderUnavailableError(f"ddgs failed ({type(last).__name__}: {str(last)[:120]})")
    return []


def _searxng(query: str, n: int, language: str, timelimit: str | None) -> list[dict]:
    base = os.environ.get(get_settings().tools.get("search", {}).get("searxng_url_env", "SEARXNG_URL"))
    if not base:
        raise ProviderUnavailableError("SEARXNG_URL is not set")
    params = {"q": query, "format": "json", "language": language or "all",
              "time_range": {"d": "day", "w": "week", "m": "month", "y": "year"}.get(timelimit or "")}
    data = http.get_json(base.rstrip("/") + "/search", params=params, provider="searxng", cache_ttl=600,
                         allow_private=True)
    return [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", ""),
             "published": r.get("publishedDate")} for r in data.get("results", [])[:n]]


def _tavily(query: str, n: int, timelimit: str | None) -> list[dict]:
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        raise ProviderUnavailableError("TAVILY_API_KEY is not set")
    body = {"query": query, "max_results": n, "search_depth": "basic",
            "time_range": {"d": "day", "w": "week", "m": "month", "y": "year"}.get(timelimit or "")}
    data = http.post_json("https://api.tavily.com/search", body, headers={"Authorization": f"Bearer {key}"},
                          provider="tavily")
    return [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", ""),
             "published": r.get("published_date")} for r in data.get("results", [])]


def _firecrawl(query: str, n: int) -> list[dict]:
    key = os.environ.get("FIRECRAWL_API_KEY")
    if not key:
        raise ProviderUnavailableError("FIRECRAWL_API_KEY is not set")
    data = http.post_json("https://api.firecrawl.dev/v2/search", {"query": query, "limit": n},
                          headers={"Authorization": f"Bearer {key}"}, provider="firecrawl")
    web = (data.get("data") or {}).get("web", []) if isinstance(data.get("data"), dict) else data.get("data", [])
    return [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("description", "")} for r in web]


def search_with_fallback(query: str, n: int, region: str = "", language: str = "", timelimit: str | None = None,
                         providers: list[str] | None = None) -> tuple[str, list[dict], list[str]]:
    """Try each provider in turn. Returns (provider used, results, errors from providers that failed)."""
    cfg = get_settings().tools.get("search", {})
    order = providers or cfg.get("providers", ["ddgs"])
    region = region or cfg.get("default_region", "wt-wt")
    errors = []
    for name in order:
        try:
            if name == "ddgs":
                results = _ddgs(query, n, region, timelimit)
            elif name == "searxng":
                results = _searxng(query, n, language, timelimit)
            elif name == "tavily":
                results = _tavily(query, n, timelimit)
            elif name == "firecrawl":
                results = _firecrawl(query, n)
            else:
                errors.append(f"{name}: unknown provider")
                continue
        except Exception as e:
            errors.append(f"{name}: {e}")
            log.info("search provider %s failed: %s", name, e)
            continue
        if results:
            return name, results, errors
        errors.append(f"{name}: no results")
    return "", [], errors


def _filter(results: list[dict], include: str, exclude: str) -> list[dict]:
    inc = [d.strip().lower().removeprefix("www.") for d in include.split(",") if d.strip()]
    exc = [d.strip().lower().removeprefix("www.") for d in exclude.split(",") if d.strip()]
    out, seen = [], set()
    for r in results:
        d = domain(r["url"])
        key = r["url"].split("#")[0].rstrip("/").lower()
        if key in seen:
            continue
        if inc and not any(d == x or d.endswith("." + x) for x in inc):
            continue
        if any(d == x or d.endswith("." + x) for x in exc):
            continue
        seen.add(key)
        out.append(r)
    return out


@agent_tool(category="internet", untrusted_output=True, provider="ddgs | searxng | tavily | firecrawl", tags=["web", "search", "current"],
            dependencies=["ddgs"], optional_key_env=["SEARXNG_URL", "TAVILY_API_KEY", "FIRECRAWL_API_KEY"],
            reference="HF First_agent_template web_search; agno duckduckgo.py, searxng.py")
def web_search(query: str, max_results: int = 8, include_domains: str = "", exclude_domains: str = "",
               region: str = "", time_range: str = "") -> str:
    """Searches the web and returns numbered results with title, URL and snippet. Snippets are unverified; open
    important pages with extract_webpage_content before relying on them.

    Args:
        query: What to search for.
        max_results: Number of results, 1 to 20.
        include_domains: Optional comma-separated domains to keep, e.g. 'arxiv.org,github.com'.
        exclude_domains: Optional comma-separated domains to drop, e.g. 'pinterest.com'.
        region: Optional region/language code such as 'us-en', 'tr-tr' or 'de-de'.
        time_range: Optional recency filter: 'd' (day), 'w' (week), 'm' (month) or 'y' (year).
    """
    n = clamp(max_results, 1, 20)
    q = query.strip()
    if not q:
        raise EmptyResultError("The query is empty.")
    inc = include_domains.strip()
    if inc and "," not in inc:
        q += f" site:{inc}"
    provider, results, errors = search_with_fallback(q, n * 2 if inc or exclude_domains else n, region,
                                                     region.split("-")[-1] if region else "",
                                                     time_range or None)
    results = [r for r in _filter(results, include_domains, exclude_domains) if not is_block_title(clean(r["title"]))][:n]
    if not results:
        detail = "; ".join(errors) or "no results"
        raise EmptyResultError(f"No web results for '{query}' ({detail}). Try a shorter or different query.")
    lines = [f"Web results for '{query}' (provider: {provider}{'; fallbacks: ' + '; '.join(errors) if errors else ''}):"]
    for r in results:
        sid = cite(r["url"], clean(r["title"]), "snippet", provider, r.get("published"), "web_search")
        date = f" ({r['published'][:10]})" if r.get("published") else ""
        lines.append(f"[{sid}] {clean(r['title'])[:200]}{date}\n    {r['url']}\n    {clean(r['snippet'])[:400]}")
    return ToolResult("\n".join(lines), data=results, metadata={"provider": provider, "fallback_errors": errors})
