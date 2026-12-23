"""Small helpers shared by several tools. (Modules starting with '_' are not scanned for tools.)"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from config.settings import get_settings
from core.exceptions import ToolError

# Phrases of pages that check for robots or refuse them. They only count on a page with hardly any other text.
_BLOCK_PAGE = re.compile(
    r"checking your browser|verify(ing)? (that )?you are (a )?human|are you (a )?(human|robot)|not a robot|"
    r"human verification|prove (that )?you'?re? (are )?(a )?human|just a moment\W|recaptcha|hcaptcha|"
    r"complete the captcha|enable javascript and cookies to continue|unusual traffic|"
    r"access (to this page )?(has been |is )?(denied|blocked)(?! to (the )?(full|pdf))|automated (access|requests?)|"
    r"security (check|verification)|client challenge|enable javascript to proceed|you'?re not a (ro)?bot|"
    r"wait while we verify your request|(solve|complete) (this|the) captcha|radware captcha|"
    r"problem providing the content you requested|request unsuccessful\. incapsula|you have been blocked", re.I)
# In a list of search results only the title is known, so it must be nothing but such a phrase.
_BLOCK_TITLE = re.compile(
    r"\s*(client challenge|radware captcha page|making sure you'?re not a (ro)?bot|"
    r"checking your browser\b.{0,40}|just a moment|access denied|attention required!?( \| cloudflare)?|"
    r"are you (a )?(human|robot)|human verification|verify(ing)? (that )?you are (a )?human|security check)\W*", re.I)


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


def is_block_page(title: str, text: str) -> bool:
    """Is this a check for robots instead of the page that was asked for?"""
    return len(text) < 1500 and _BLOCK_PAGE.search(f"{title}\n{text}") is not None


def is_block_title(title: str) -> bool:
    return _BLOCK_TITLE.fullmatch(title) is not None


def refuse_block_page(url: str, title: str, text: str) -> None:
    """Such a page is not a source, and the check is not ours to pass."""
    if is_block_page(title, text):
        site = domain(url)
        raise ToolError(f"{site} shows a check for robots instead of the page. Do not try {site} again; use another "
                        "source or the abstract.")


# Between sentences and in front of every line that has text. Nothing is removed: the parts joined are the text.
_SENTENCE_END = re.compile(r"(?<=[.!?;])(?=[ \t]+[A-Z(])|(?<=[。！？；])|(?<=\n)(?=[^\n]*\S)")
_RESULT_WORDS = re.compile(
    r"\b(results?|show(s|ed|n)?|found|finds?|conclu\w*|demonstrat\w*|achiev\w*|report|reveal\w*|suggest\w*|estimat\w*|"
    r"significan\w*|reduc\w*|increas\w*|compared|improv\w*|confidence|hazard|ratio)\b", re.I)


def key_sentences(text: str, limit: int) -> str:
    """An abstract or page in at most `limit` characters: the first sentence, then those with numbers and results, which often
    come last. They keep their order and their lines, a table row brings its header, and [...] shows what is left out."""
    if len(text) <= limit:
        return text
    size = min(500, max(300, limit // 3))            # a long line without sentences is cut into pieces, between words
    parts = [p for s in _SENTENCE_END.split(text) for p in re.findall(rf".{{1,{size}}}(?:\s|$)|\S+\s?", s, re.S)]
    last, header = len(parts) - 1, {}                # row of a table -> its first row
    for i, p in enumerate(parts):
        if p.lstrip().startswith("|"):
            header[i] = header.get(i - 1, i)

    def score(i: int) -> float:
        s = parts[i]
        return (10 if i == 0 else 0) + 2 * bool(re.search(r"\d", s)) + min(2, len(_RESULT_WORDS.findall(s))) \
            + (1.5 if i == last else 0) + i / len(parts)

    keep, room = set(), limit - 6
    for i in sorted(range(len(parts)), key=score, reverse=True):
        new = {i, header.get(i, i)} - keep
        cost = sum(len(parts[n]) + 7 * (n - 1 not in keep and n + 1 not in keep) for n in new)
        if cost <= room:
            keep |= new
            room -= cost
    if not keep:
        return text[:limit] + "..."
    out, previous = "", -1
    for i in sorted(keep):
        if i != previous + 1:
            out = out.rstrip() + ("\n[...]\n" + parts[i] if out.endswith("\n") else " [...] " + parts[i].lstrip())
        else:
            out += parts[i]
        previous = i
    return (out.rstrip() + (" [...]" if previous != last else "")).strip()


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
