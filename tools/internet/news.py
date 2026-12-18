"""News search (DDGS news) and RSS/Atom feed reading (feedparser)."""

from __future__ import annotations

from core import http
from core.exceptions import EmptyResultError, ProviderUnavailableError
from core.observation import ToolResult, cite
from core.tool_registry import agent_tool
from tools._util import clamp, clean


def _ddgs_news(query: str, n: int, region: str, timelimit: str | None) -> list[dict]:
    from ddgs import DDGS

    return DDGS(timeout=15).news(query, region=region, max_results=n, timelimit=timelimit)


@agent_tool(category="internet", untrusted_output=True, provider="ddgs", tags=["news", "current", "headlines"], dependencies=["ddgs"],
            reference="agno duckduckgo.py (news)")
def search_news(query: str, max_results: int = 8, time_range: str = "w", region: str = "us-en") -> str:
    """Searches recent news articles and returns title, source, publication date, URL and a short excerpt.

    Args:
        query: The news topic, e.g. 'NVIDIA GPU'.
        max_results: Number of articles, 1 to 20.
        time_range: 'd' (last day), 'w' (week), 'm' (month) or '' for any time.
        region: Region code such as 'us-en' or 'tr-tr'.
    """
    n = clamp(max_results, 1, 20)
    try:
        found = _ddgs_news(query, n, region or "us-en", time_range or None)
    except Exception as e:  # fall back to general web search restricted in time, through its provider chain
        from tools.internet.search import search_with_fallback

        provider, results, errors = search_with_fallback(f"{query} news", n, region or "", "", time_range or None)
        if not results:
            raise ProviderUnavailableError(f"News search failed ({type(e).__name__}: {str(e)[:150]}); web search "
                                           f"fallback failed too ({'; '.join(errors)})") from e
        found = [{"title": r["title"], "url": r["url"], "body": r["snippet"], "date": r.get("published"),
                  "source": f"web search via {provider}"} for r in results]
    if not found:
        raise EmptyResultError(f"No news found for '{query}' in time range '{time_range or 'any'}'.")
    found = sorted(found, key=lambda r: r.get("date") or "", reverse=True)
    lines = [f"News for '{query}' (newest first):"]
    for r in found:
        url = r.get("url", "")
        sid = cite(url, clean(r.get("title")), "snippet", r.get("source", "news"), r.get("date"), "search_news")
        lines.append(f"[{sid}] {clean(r.get('title'))} — {r.get('source', '?')}, {str(r.get('date', '?'))[:16]}\n"
                     f"    {url}\n    {clean(r.get('body'))[:350]}")
    return ToolResult("\n".join(lines), data=found)


@agent_tool(category="internet", untrusted_output=True, provider="feedparser", tags=["rss", "feed", "news", "blog", "arxiv"],
            dependencies=["feedparser"], reference="public-apis: RSS feeds; feedparser docs")
def read_rss_feed(url: str, max_items: int = 10) -> str:
    """Reads an RSS or Atom feed and returns its newest items with title, date, link and summary. Works with blogs,
    news sites and arXiv listing feeds such as https://rss.arxiv.org/rss/cs.CV.

    Args:
        url: The feed URL.
        max_items: Number of items, 1 to 50.
    """
    import feedparser

    text = http.get_text(url, provider="rss", cache_ttl=900)
    feed = feedparser.parse(text)
    if feed.bozo and not feed.entries:
        raise EmptyResultError(f"'{url}' is not a readable RSS/Atom feed ({feed.bozo_exception}).")
    title = feed.feed.get("title", url)
    lines = [f"Feed: {title} ({len(feed.entries)} items, showing {min(len(feed.entries), clamp(max_items, 1, 50))})"]
    items = []
    for entry in feed.entries[: clamp(max_items, 1, 50)]:
        link = entry.get("link", url)
        date = entry.get("published") or entry.get("updated") or ""
        sid = cite(link, clean(entry.get("title")), "snippet", title, date, "read_rss_feed")
        summary = clean(entry.get("summary", ""))[:400]
        items.append({"title": entry.get("title"), "link": link, "date": date})
        lines.append(f"[{sid}] {clean(entry.get('title'))} ({date[:25]})\n    {link}\n    {summary}")
    return ToolResult("\n".join(lines), data=items)
