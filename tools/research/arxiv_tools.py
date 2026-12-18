"""arXiv search through the official Atom API (keyless; arXiv asks for at most one request every 3 seconds).
Reference: agno arxiv.py (uses the `arxiv` package); here the API is called directly to avoid the dependency.
API manual: https://info.arxiv.org/help/api/user-manual.html"""

from __future__ import annotations

import re

from core import http
from core.exceptions import EmptyResultError
from core.observation import ToolResult
from core.tool_registry import agent_tool
from tools._util import clamp, clean
from tools.research._papers import format_papers

API = "https://export.arxiv.org/api/query"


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
            'ti:transformer AND au:vaswani'.
        max_results: Number of papers, 1 to 30.
        sort_by: 'relevance', 'submitted' (newest first) or 'updated'.
        category: Optional arXiv category such as 'cs.CV', 'cs.LG' or 'eess.IV'.
    """
    q = query.strip()
    if not re.search(r"\b(ti|au|abs|all|cat):", q):
        words = " AND ".join(f"all:{w}" for w in re.findall(r"[\w\-]+", q)[:12])
        q = words or q
    if category:
        q = f"({q}) AND cat:{category.strip()}"
    sort = {"relevance": "relevance", "submitted": "submittedDate", "updated": "lastUpdatedDate",
            "date": "submittedDate", "latest": "submittedDate"}.get(sort_by.lower(), "relevance")
    text = http.get_text(API, params={"search_query": q, "start": 0, "max_results": clamp(max_results, 1, 30),
                                      "sortBy": sort, "sortOrder": "descending"}, provider="arxiv", cache_ttl=3600)
    papers = parse_feed(text)
    if not papers:
        raise EmptyResultError(f"arXiv has no papers for '{query}'. Use fewer or broader words.")
    return ToolResult(format_papers(f"arXiv results for '{query}' (sorted by {sort}):", papers, "search_arxiv"),
                      data=papers)


def arxiv_by_id(arxiv_id: str) -> dict | None:
    text = http.get_text(API, params={"id_list": arxiv_id.strip()}, provider="arxiv", cache_ttl=86400)
    papers = parse_feed(text)
    return papers[0] if papers and papers[0].get("title") else None
