"""Reading web pages.

- `visit_webpage` returns the whole page as Markdown (from the HF Space template's VisitWebpageTool).
- `extract_webpage_content` returns only the parts that match what you are looking for
  (adapted from an earlier agent's read_web_page), which keeps the prompt small.

Both register the page as a *read* source, which verification treats as verified (the agent saw the original).
For JavaScript-heavy pages, connect the Playwright MCP server (config/mcp_servers.yaml); with `pip install
crawl4ai` you can also adapt agno's crawl4ai.py.
"""

from __future__ import annotations

from core import http
from core.exceptions import ToolError
from core.observation import ToolResult, current_run, cite
from core.tool_registry import agent_tool
from tools._open_records import open_record
from tools._util import best_passages, cut, html_to_text, refuse_block_page

_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/130.0 Safari/537.36 research-agent",
    "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
}


def _resolve(url_or_id: str) -> str:
    """Accept a URL or a source id like 'S3' from an earlier search."""
    value = str(url_or_id).strip().strip("[]")
    run = current_run()
    if value.upper() in run.sources:
        return run.sources[value.upper()].url
    if not value.startswith(("http://", "https://")):
        if "." in value and " " not in value:
            return "https://" + value
        raise ToolError(f"'{url_or_id}' is not a URL or a known source id (like S3).")
    return value


def fetch_page(url: str) -> tuple[str, str, str | None]:
    """(title, text, published date). Pages with an official API for programs are read from there."""
    record = open_record(url)
    if record:
        return record
    response = http.request("GET", url, headers=_BROWSER_HEADERS, provider=url.split("/")[2], cache_ttl=1800)
    ctype = response.headers.get("Content-Type", "")
    if "pdf" in ctype or url.lower().endswith(".pdf"):
        from tools.local.documents import pdf_bytes_to_text

        return url.rsplit("/", 1)[-1], pdf_bytes_to_text(response.content), None
    if not any(t in ctype for t in ("html", "xml", "text")) and ctype:
        raise ToolError(f"{url} is not a web page (Content-Type: {ctype}).")
    title, text, published = html_to_text(response.content, url)
    refuse_block_page(url, title, text)
    return title, text, published


@agent_tool(category="internet", untrusted_output=True, provider="requests + markdownify", tags=["browse", "webpage", "read", "url"],
            dependencies=["bs4", "markdownify"], reference="HF First_agent_template tools/visit_webpage.py")
def visit_webpage(url: str) -> str:
    """Opens a web page (or an online PDF) and returns its readable content as Markdown.

    Args:
        url: The full URL, or a source id such as 'S3' from an earlier search result.
    """
    link = _resolve(url)
    title, text, published = fetch_page(link)
    sid = cite(link, title, "read", "web", published, "visit_webpage")
    date = f"\nPublished: {published}" if published else ""
    return ToolResult(f"[{sid}] {title}\n{link}{date}\n\n{cut(text, 15000)}", data={"title": title, "url": link})


@agent_tool(category="internet", untrusted_output=True, provider="requests + bs4", tags=["browse", "webpage", "extract", "read", "verify"],
            dependencies=["bs4"], reference="earlier agent read_web_page")
def extract_webpage_content(url: str, looking_for: str = "") -> str:
    """Opens a web page and returns the passages that match what you are looking for, plus its title and date.
    Use it to verify a claim from a search snippet against the original page.

    Args:
        url: The full URL, or a source id such as 'S3' from an earlier search result.
        looking_for: 3 to 10 words the useful passages probably contain, e.g. 'release date memory bandwidth'.
            Leave empty to get the beginning of the page.
    """
    link = _resolve(url)
    title, text, published = fetch_page(link)
    if not text.strip():
        raise ToolError(f"{link} has no readable text (it may need JavaScript; try the Playwright MCP server).")
    sid = cite(link, title, "read", "web", published, "extract_webpage_content")
    body = best_passages(text, looking_for, 6000) if looking_for else text[:6000]
    date = f"Published: {published}\n" if published else ""
    return ToolResult(f"[{sid}] {title}\n{link}\n{date}\n{body}", data={"title": title, "url": link,
                                                                     "published": published})
