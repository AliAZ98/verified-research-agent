"""arXiv search through the official Atom API (keyless; arXiv asks for at most one request every 3 seconds).
Reference: agno arxiv.py (uses the `arxiv` package); here the API is called directly to avoid the dependency.
API manual: https://info.arxiv.org/help/api/user-manual.html"""

from __future__ import annotations

import re

from core import http
from core.exceptions import EmptyResultError
from core.observation import ToolResult, current_run
from core.tool_registry import agent_tool
from tools._util import clamp, clean
from tools.research._papers import format_papers

API = "https://export.arxiv.org/api/query"
# Archives whose papers are filed under subcategories only (physics.ao-ph): cat:physics alone matches nothing.
_ARCHIVES = {"astro-ph", "cond-mat", "cs", "econ", "eess", "math", "nlin", "physics", "q-bio", "q-fin", "stat"}
# arXiv does not index these words, so a search that requires them finds nothing.
_STOP_WORDS = set("a all an and are as at be but by can do for from has have how if in into is it its no not of on or our "
                  "such that the their then there these they this to under using via was we were what when which will with "
                  "you your".split())
PAUSE = 3  # seconds between two requests, as arXiv asks
MIN_LOOSE_WORDS = 3  # with fewer words, "any of the words" would only return unrelated papers


def parse_feed(text: str) -> list[dict]:
    import feedparser

    papers = []
    for e in feedparser.parse(text).entries:
        arxiv_id = e.get("id", "").rsplit("/abs/", 1)[-1]
        pdf = next((l.href for l in e.get("links", []) if l.get("type") == "application/pdf"), None)
        papers.append({
            "title": clean(e.get("title")), "authors": [a.get("name") for a in e.get("authors", [])],
            "year": (e.get("published") or "")[:4], "published": (e.get("published") or "")[:10],
            "updated": (e.get("updated") or "")[:10], "venue": e.get("arxiv_journal_ref") or "arXiv preprint",
            "doi": e.get("arxiv_doi"), "arxiv_id": re.sub(r"v\d+$", "", arxiv_id), "url": e.get("id"),
            "pdf_url": pdf, "abstract": clean(e.get("summary")), "source": "arxiv",
            "categories": [t.get("term") for t in e.get("tags", [])], "comment": e.get("arxiv_comment"),
        })
    return papers


@agent_tool(category="research", untrusted_output=True, provider="arxiv", tags=["papers", "arxiv", "preprints", "machine_learning",
            "computer_vision", "latest"], dependencies=["feedparser"], reference="agno arxiv.py; public-apis: arXiv")
def search_arxiv(query: str, max_results: int = 8, sort_by: str = "relevance", category: str = "") -> str:
    """Searches arXiv preprints and returns title, authors, date, arXiv id, PDF link and abstract.

    Args:
        query: Search words, e.g. 'conformal prediction medical image segmentation'. Field prefixes work too:
            'ti:transformer AND au:vaswani'. If no paper has all words, the closest matches are returned and marked so.
        max_results: Number of papers, 1 to 30.
        sort_by: 'relevance', 'submitted' (newest first) or 'updated'.
        category: Optional arXiv category such as 'cs.CV' or 'eess.IV', or a whole archive such as 'physics'.
    """
    sort = {"relevance": "relevance", "submitted": "submittedDate", "updated": "lastUpdatedDate",
            "date": "submittedDate", "latest": "submittedDate"}.get(sort_by.lower(), "relevance")
    for i, (q, order, note) in enumerate(_searches(query.strip(), category.strip(), sort)):
        if i and not current_run().wait(PAUSE):
            break
        text = http.get_text(API, params={"search_query": q, "start": 0, "max_results": clamp(max_results, 1, 30),
                                          "sortBy": order, "sortOrder": "descending"}, provider="arxiv", cache_ttl=3600)
        if papers := parse_feed(text):
            return ToolResult(format_papers(f"arXiv results for '{query}' ({note}sorted by {order}):", papers, "search_arxiv"),
                              data=papers)
    raise EmptyResultError(f"arXiv has no papers for '{query}'. Use fewer or broader words.")


def _searches(query: str, category: str, sort: str) -> list[tuple[str, str, str]]:
    """What to ask arXiv, strictest first, as (query, order, note for the reader). A query with field prefixes is used as it is."""
    if re.search(r"\b(ti|au|abs|all|cat):", query):
        wanted, loose, title = query, "", False
    else:
        every = re.findall(r"[^\W_]+(?:-[^\W_]+)*", query)
        words = [w for w in every if w.lower() not in _STOP_WORDS and len(w) > 1][:12]
        title = len(every) >= 3 and (len(every) - len(words) >= 2 or all(w[0].isupper() for w in words))
        wanted = " AND ".join(f"all:{w}" for w in words) or query
        loose = " OR ".join(f"all:{w}" for w in words) if len(words) >= MIN_LOOSE_WORDS else ""
    searches = [(wanted, sort, "")]
    if category:
        inside = f"(cat:{category} OR cat:{category}.*)" if category.lower() in _ARCHIVES else f"cat:{category}"
        searches = [(f"({wanted}) AND {inside}", sort, ""), (wanted, sort, f"nothing in category {category}, so from all of arXiv; ")]
    if title:                                        # "Attention Is All You Need": the words alone find other papers first
        searches.insert(0, (f'ti:"{" ".join(every)}"', sort, ""))
    if loose:
        searches.append((loose, "relevance", "NO paper has all these words; these share only some of them and may be about "
                                             "something else; "))
    return searches


def arxiv_by_id(arxiv_id: str) -> dict | None:
    text = http.get_text(API, params={"id_list": arxiv_id.strip()}, provider="arxiv", cache_ttl=86400)
    papers = parse_feed(text)
    return papers[0] if papers and papers[0].get("title") else None
