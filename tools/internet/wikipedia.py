"""Wikipedia through the MediaWiki search API and the REST page-summary API (keyless).
Reference: public-apis (Open Data -> Wikipedia); agno wikipedia.py uses the `wikipedia` package instead."""

from __future__ import annotations

from urllib.parse import quote

from core import http
from core.exceptions import EmptyResultError
from core.observation import ToolResult, cite
from core.tool_registry import agent_tool
from tools._util import clamp, clean


@agent_tool(category="internet", untrusted_output=True, provider="wikipedia", tags=["encyclopedia", "background", "definition", "facts"],
            reference="public-apis: Wikipedia; agno wikipedia.py")
def search_wikipedia(query: str, max_results: int = 3, language: str = "en") -> str:
    """Searches Wikipedia and returns the summary of the best matching articles with their links.

    Args:
        query: Topic to look up, e.g. 'conformal prediction'.
        max_results: Number of articles to summarize, 1 to 5.
        language: Wikipedia language code, e.g. 'en', 'tr', 'de'.
    """
    base = f"https://{language}.wikipedia.org"
    found = http.get_json(f"{base}/w/api.php", params={"action": "query", "list": "search", "srsearch": query,
                                                       "format": "json", "srlimit": clamp(max_results, 1, 5)},
                          provider="wikipedia", cache_ttl=86400)
    hits = found.get("query", {}).get("search", [])
    if not hits:
        raise EmptyResultError(f"Wikipedia ({language}) has no article matching '{query}'.")
    lines, data = [], []
    for hit in hits:
        title = hit["title"]
        try:
            summary = http.get_json(f"{base}/api/rest_v1/page/summary/{quote(title.replace(' ', '_'))}",
                                    provider="wikipedia", cache_ttl=86400)
            extract = summary.get("extract", "")
            url = summary.get("content_urls", {}).get("desktop", {}).get("page", f"{base}/wiki/{quote(title)}")
            updated = summary.get("timestamp")
        except Exception:
            extract, url, updated = clean(hit.get("snippet")), f"{base}/wiki/{quote(title)}", None
        sid = cite(url, f"Wikipedia: {title}", "read", "wikipedia", updated, "search_wikipedia")
        data.append({"title": title, "url": url, "extract": extract})
        lines.append(f"[{sid}] {title}\n    {url}\n    {extract[:1500]}")
    return ToolResult("\n\n".join(lines), data=data)
