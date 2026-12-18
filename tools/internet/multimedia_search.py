"""Image and video search through DDGS (keyless). Results are links and metadata only; nothing is downloaded."""

from __future__ import annotations

from core.exceptions import EmptyResultError, ProviderUnavailableError
from core.observation import ToolResult, cite
from core.tool_registry import agent_tool
from tools._util import clamp, clean


@agent_tool(category="internet", untrusted_output=True, provider="ddgs", tags=["image", "images", "picture", "photo"],
            dependencies=["ddgs"], reference="agno duckduckgo.py; searxng.py image_search")
def search_images(query: str, max_results: int = 8, license: str = "") -> str:
    """Searches images on the web and returns title, image URL, source page and size. Nothing is downloaded.

    Args:
        query: What the images should show, e.g. 'U-Net architecture diagram'.
        max_results: Number of images, 1 to 20.
        license: Optional license filter: 'any', 'public', 'share', 'shareCommercially', 'modify'.
    """
    from ddgs import DDGS

    try:
        found = DDGS(timeout=15).images(query, max_results=clamp(max_results, 1, 20), license_image=license or None)
    except Exception as e:
        raise ProviderUnavailableError(f"Image search failed ({type(e).__name__}: {str(e)[:150]})") from e
    if not found:
        raise EmptyResultError(f"No images found for '{query}'.")
    lines = [f"Images for '{query}':"]
    for r in found:
        page = r.get("url") or r.get("image")
        sid = cite(page, clean(r.get("title")), "snippet", r.get("source", "images"), None, "search_images")
        lines.append(f"[{sid}] {clean(r.get('title'))[:120]} ({r.get('width')}x{r.get('height')})\n"
                     f"    image: {r.get('image')}\n    page: {page}")
    return ToolResult("\n".join(lines), data=found)


@agent_tool(category="internet", untrusted_output=True, provider="ddgs", tags=["video", "videos", "youtube", "lecture", "tutorial"],
            dependencies=["ddgs"], reference="agno duckduckgo.py; searxng.py video_search")
def search_videos(query: str, max_results: int = 8) -> str:
    """Searches videos (YouTube and others) and returns title, publisher, duration, date and URL.

    Args:
        query: What the videos should be about, e.g. 'nnU-Net tutorial'.
        max_results: Number of videos, 1 to 20.
    """
    from ddgs import DDGS

    try:
        found = DDGS(timeout=15).videos(query, max_results=clamp(max_results, 1, 20))
    except Exception as e:
        raise ProviderUnavailableError(f"Video search failed ({type(e).__name__}: {str(e)[:150]})") from e
    if not found:
        raise EmptyResultError(f"No videos found for '{query}'.")
    lines = [f"Videos for '{query}':"]
    for r in found:
        url = r.get("content") or r.get("embed_url") or ""
        sid = cite(url, clean(r.get("title")), "snippet", r.get("publisher", "video"), r.get("published"),
                   "search_videos")
        lines.append(f"[{sid}] {clean(r.get('title'))[:150]} — {r.get('publisher', '?')}, "
                     f"{r.get('duration', '?')}, {str(r.get('published', '?'))[:10]}\n    {url}\n"
                     f"    {clean(r.get('description'))[:250]}")
    return ToolResult("\n".join(lines), data=found)
