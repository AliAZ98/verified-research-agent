"""OpenAlex: works and authors (keyless; ~100k calls/day; OPENALEX_API_KEY raises limits).
`search_openalex` and `find_researcher` are adapted from search_openalex() and find_person() in
E:\\Research_agent\\app.py (your current agent), keeping their safeguards against mixing up people with the same name.
Docs: https://docs.openalex.org"""

from __future__ import annotations

import os

from core import http
from core.exceptions import EmptyResultError
from core.observation import ToolResult, cite
from core.tool_registry import agent_tool
from tools._util import clamp
from tools.research._papers import format_papers

API = "https://api.openalex.org"


def _params(extra: dict) -> dict:
    key = os.environ.get("OPENALEX_API_KEY")
    return {**extra, **({"api_key": key} if key else {})}


def abstract_from_index(index: dict | None) -> str:
    """OpenAlex stores abstracts as {word: [positions]}; put the words back in order."""
    words = [(i, w) for w, places in (index or {}).items() for i in places]
    return " ".join(w for _, w in sorted(words))


def work_to_paper(w: dict) -> dict:
    loc = w.get("primary_location") or {}
    best = w.get("best_oa_location") or {}
    ids = w.get("ids") or {}
    arxiv = None
    for l in w.get("locations") or []:
        url = (l.get("landing_page_url") or "")
        if "arxiv.org/abs/" in url:
            arxiv = url.rsplit("/", 1)[-1]
    return {
        "title": w.get("title") or w.get("display_name"), "year": w.get("publication_year"),
        "published": w.get("publication_date"),
        "authors": [(a.get("author") or {}).get("display_name") for a in w.get("authorships") or []],
        "venue": ((loc.get("source") or {}).get("display_name")) or w.get("type"),
        "doi": (w.get("doi") or "").removeprefix("https://doi.org/") or None, "arxiv_id": arxiv,
        "url": w.get("doi") or ids.get("openalex") or w.get("id"), "openalex_id": w.get("id"),
        "abstract": abstract_from_index(w.get("abstract_inverted_index")), "citations": w.get("cited_by_count"),
        "pdf_url": best.get("pdf_url"), "source": "openalex", "type": w.get("type"),
        "open_access": (w.get("open_access") or {}).get("is_oa"),
    }


@agent_tool(category="research", untrusted_output=True, provider="openalex", tags=["papers", "scholar", "journals", "conferences", "search"],
            optional_key_env=["OPENALEX_API_KEY"], reference="E:\\Research_agent\\app.py search_openalex; "
            "public-apis: OpenAlex")
def search_openalex(query: str, max_results: int = 8, from_year: int = 0, sort: str = "relevance",
                    computer_science_only: bool = False, open_access_only: bool = False) -> str:
    """Searches OpenAlex (250M+ works: journals, conferences, preprints) and returns papers with venue, citations,
    open-access PDF and abstract.

    Args:
        query: Search words, e.g. 'conformal prediction segmentation'.
        max_results: Number of papers, 1 to 50.
        from_year: Only papers published in or after this year (0 = any).
        sort: 'relevance', 'date' (newest first) or 'citations' (most cited first).
        computer_science_only: Keep only papers whose main field is Computer Science.
        open_access_only: Keep only papers with a free full text.
    """
    filters = []
    if from_year:
        filters.append(f"from_publication_date:{int(from_year)}-01-01")
    if computer_science_only:
        filters.append("primary_topic.field.id:17")
    if open_access_only:
        filters.append("open_access.is_oa:true")
    order = {"date": "publication_date:desc", "citations": "cited_by_count:desc"}.get(sort)
    data = http.get_json(f"{API}/works", params=_params({"search": query, "per_page": clamp(max_results, 1, 50),
                                                         "filter": ",".join(filters) or None, "sort": order}),
                         provider="openalex", cache_ttl=3600)
    papers = [work_to_paper(w) for w in data.get("results", [])]
    if not papers:
        raise EmptyResultError(f"OpenAlex found nothing for '{query}'.")
    total = (data.get("meta") or {}).get("count", "?")
    return ToolResult(format_papers(f"OpenAlex results for '{query}' ({total} total, sort={sort}):", papers,
                                    "search_openalex"), data=papers)


@agent_tool(category="research", untrusted_output=True, provider="openalex", tags=["author", "researcher", "person", "profile", "orcid"],
            optional_key_env=["OPENALEX_API_KEY"], reference="E:\\Research_agent\\app.py find_person")
def find_researcher(name: str, affiliation: str = "") -> str:
    """Looks up researchers by name in OpenAlex: institutions over time, ORCID, topics, paper and citation counts and
    most cited papers. Several people can share a name; each profile is listed separately.

    Args:
        name: The person's full name, e.g. 'Kaiming He'.
        affiliation: Optional university, company or city to put the best match first.
    """
    data = http.get_json(f"{API}/authors", params=_params({"search": name, "per_page": 6}), provider="openalex",
                         cache_ttl=86400)
    authors = data.get("results", [])
    if not authors:
        raise EmptyResultError(f"No researcher profile found for '{name}'. Do not guess who this is.")

    def places(a):
        return [(i.get("institution") or {}).get("display_name") or "" for i in a.get("affiliations") or []] or [
            i.get("display_name", "") for i in a.get("last_known_institutions") or []]

    wanted = affiliation.lower().strip()
    if wanted:
        authors.sort(key=lambda a: not any(wanted in p.lower() for p in places(a)))
    lines = ["These are separate profiles; different profiles can be different people with the same name."]
    for a in authors[:4]:
        try:
            works = http.get_json(f"{API}/works", params=_params({"filter": f"author.id:{a['id'].rsplit('/', 1)[-1]}",
                                                                  "sort": "cited_by_count:desc", "per_page": 5}),
                                  provider="openalex", cache_ttl=86400).get("results", [])
        except Exception:
            works = []
        history = [f"{(i.get('institution') or {}).get('display_name')} ({min(i['years'])}-{max(i['years'])})"
                   for i in a.get("affiliations") or [] if i.get("years")]
        topics = ", ".join(t["display_name"] for t in (a.get("topics") or [])[:5])
        sid = cite(a["id"], f"OpenAlex profile: {a['display_name']}", "paper", "openalex", None, "find_researcher")
        top = "; ".join(f"{w.get('title')} ({w.get('publication_year')}, cited {w.get('cited_by_count', 0)}x)"
                        for w in works)
        lines.append(f"[{sid}] {a['display_name']} — ORCID {a.get('orcid') or 'none'}\n"
                     f"    Institutions: {'; '.join(history) or ', '.join(places(a)) or 'unknown'}\n"
                     f"    Works: {a.get('works_count', 0)}, cited {a.get('cited_by_count', 0)}x; topics: "
                     f"{topics or 'unknown'}\n    Most cited: {top or 'none listed'}\n    {a['id']}")
    return ToolResult("\n\n".join(lines), data=authors[:4])
