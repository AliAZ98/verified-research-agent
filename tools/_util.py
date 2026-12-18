"""Small helpers shared by several tools. (Modules starting with '_' are not scanned for tools.)"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from config.settings import get_settings


def clean(text: str | None) -> str:
    """Strip HTML tags and collapse whitespace."""
    return " ".join(re.sub(r"<[^>]+>", " ", text or "").split())


def domain(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


def clamp(value: int, low: int, high: int) -> int:
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = low
    return max(low, min(high, value))


def max_chars() -> int:
    return int(get_settings().tools.get("local", {}).get("max_read_chars", 20000))


def cut(text: str, limit: int | None = None) -> str:
    limit = limit or max_chars()
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[{len(text) - limit} more characters not shown]"


def html_to_text(html: str | bytes, url: str = "") -> tuple[str, str, str | None]:
    """Turn an HTML page into readable Markdown-ish text. Returns (title, text, published date or None).

    Uses trafilatura when it is installed (best main-content extraction), otherwise BeautifulSoup + markdownify with
    the usual boilerplate (scripts, navigation, footers) removed.
    """
    try:
        import trafilatura  # optional

        raw = html.decode("utf-8", "ignore") if isinstance(html, bytes) else html
        text = trafilatura.extract(raw, url=url or None, output_format="markdown", include_links=True) or ""
        meta = trafilatura.extract_metadata(raw)
        if text.strip():
            return (meta.title if meta else "") or "", text, (meta.date if meta else None)
    except ImportError:
        pass
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    title = clean(soup.title.string if soup.title and soup.title.string else "")
    published = None
    for attr in ("article:published_time", "og:published_time", "date", "pubdate", "dc.date"):
        tag = soup.find("meta", attrs={"property": attr}) or soup.find("meta", attrs={"name": attr})
        if tag and tag.get("content"):
            published = tag["content"][:25]
            break
    if published is None and soup.find("time") and soup.find("time").get("datetime"):
        published = soup.find("time")["datetime"][:25]
    for junk in soup(["script", "style", "nav", "footer", "header", "noscript", "svg", "form", "aside", "iframe"]):
        junk.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    try:
        from markdownify import markdownify

        text = markdownify(str(main), heading_style="ATX", strip=["img"])
    except ImportError:
        text = main.get_text("\n")
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return title, text, published


def split_passages(text: str, size: int = 900) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    passages, current = [], ""
    for p in paragraphs:
        if len(current) + len(p) > size and current:
            passages.append(current)
            current = ""
        current += ("\n\n" if current else "") + p
    if current:
        passages.append(current)
    return passages


def best_passages(text: str, looking_for: str, max_chars_out: int = 6000) -> str:
    """Return the passages that share the most words with `looking_for`, in document order."""
    words = {w for w in re.findall(r"[a-z0-9]{3,}", looking_for.lower())}
    passages = split_passages(text)
    if not words or not passages:
        return text[:max_chars_out]
    scored = [(sum(p.lower().count(w) for w in words), i, p) for i, p in enumerate(passages)]
    best = sorted([s for s in scored if s[0] > 0], key=lambda s: -s[0])
    chosen, total = [], 0
    for score, i, p in best:
        if total + len(p) > max_chars_out:
            break
        chosen.append((i, p))
        total += len(p)
    if not chosen:
        return text[:max_chars_out]
    return "\n\n[...]\n\n".join(p for _, p in sorted(chosen))
