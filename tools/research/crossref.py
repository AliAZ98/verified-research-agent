"""Crossref (DOI registry for most journals and conferences) and DataCite (DOIs of datasets and arXiv).
Keyless. Crossref asks for a contact email in the User-Agent for its "polite pool"; set CROSSREF_MAILTO to add one.
Docs: https://api.crossref.org/swagger-ui/index.html and https://support.datacite.org/docs/api"""

from __future__ import annotations

import os
import re

from core import http
from core.exceptions import EmptyResultError, ToolError
from core.observation import ToolResult
from core.tool_registry import agent_tool
from tools._util import clamp, clean
from tools.research._papers import format_papers

API = "https://api.crossref.org"


def _params(extra: dict) -> dict:
    mail = os.environ.get("CROSSREF_MAILTO")
    return {**extra, **({"mailto": mail} if mail else {})}


def item_to_paper(it: dict) -> dict:
    date = (it.get("issued") or {}).get("date-parts", [[None]])[0]
    return {
        "title": clean((it.get("title") or [""])[0]), "year": date[0] if date else None,
        "published": "-".join(str(x) for x in date if x) if date and date[0] else None,
        "authors": [f"{a.get('given', '')} {a.get('family', '')}".strip() or a.get("name", "")
                    for a in it.get("author") or []],
        "venue": (it.get("container-title") or [None])[0] or it.get("publisher"), "doi": it.get("DOI"),
        "url": f"https://doi.org/{it.get('DOI')}", "abstract": clean(it.get("abstract")),
        "citations": it.get("is-referenced-by-count"), "type": it.get("type"), "source": "crossref",
        "references_count": it.get("references-count"),
        "pdf_url": next((l.get("URL") for l in it.get("link") or [] if l.get("content-type") == "application/pdf"),
                        None),
    }


def clean_doi(doi: str) -> str:
    d = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", doi.strip(), flags=re.I).removeprefix("doi:").strip()
    if not d.startswith("10."):
        raise ToolError(f"'{doi}' is not a DOI (DOIs start with '10.').")
    return d


@agent_tool(category="research", untrusted_output=True, provider="crossref", tags=["papers", "doi", "journals", "metadata", "search"],
            reference="public-apis: Crossref Metadata Search")
def search_crossref(query: str, max_results: int = 8, from_year: int = 0, item_type: str = "") -> str:
    """Searches Crossref's DOI metadata (journal articles, proceedings, books) and returns title, authors, venue,
    year, DOI and citation count.

    Args:
        query: Bibliographic search words (title, authors, venue), e.g. 'nnU-Net self-configuring Isensee'.
        max_results: Number of results, 1 to 30.
        from_year: Only items published in or after this year (0 = any).
        item_type: Optional Crossref type, e.g. 'journal-article' or 'proceedings-article'.
    """
    filters = []
    if from_year:
        filters.append(f"from-pub-date:{int(from_year)}")
    if item_type:
        filters.append(f"type:{item_type}")
    data = http.get_json(f"{API}/works", params=_params({"query.bibliographic": query, "rows": clamp(max_results, 1, 30),
                                                         "filter": ",".join(filters) or None}),
                         provider="crossref", cache_ttl=3600)
    papers = [item_to_paper(i) for i in (data.get("message") or {}).get("items", [])]
    if not papers:
        raise EmptyResultError(f"Crossref found nothing for '{query}'.")
    return ToolResult(format_papers(f"Crossref results for '{query}':", papers, "search_crossref"), data=papers)


@agent_tool(category="research", untrusted_output=True, provider="crossref | datacite", tags=["doi", "metadata", "lookup", "verify"],
            reference="public-apis: Crossref, DataCite")
def lookup_doi(doi: str) -> str:
    """Looks up a DOI and returns the authoritative metadata registered for it (title, authors, venue, date, type).
    Use it to verify that a DOI exists and belongs to the paper you think it does.

    Args:
        doi: The DOI, with or without 'https://doi.org/', e.g. '10.1038/s41592-020-01008-z'.
    """
    d = clean_doi(doi)
    try:
        item = http.get_json(f"{API}/works/{d}", params=_params({}), provider="crossref", cache_ttl=86400 * 7)
        paper = item_to_paper(item["message"])
    except ToolError:
        data = http.get_json(f"https://api.datacite.org/dois/{d}", provider="datacite", cache_ttl=86400 * 7)
        a = data["data"]["attributes"]
        paper = {"title": (a.get("titles") or [{}])[0].get("title"), "year": a.get("publicationYear"),
                 "authors": [c.get("name") for c in a.get("creators") or []], "venue": a.get("publisher"),
                 "doi": d, "url": f"https://doi.org/{d}", "type": (a.get("types") or {}).get("resourceTypeGeneral"),
                 "abstract": clean(((a.get("descriptions") or [{}])[0]).get("description")), "source": "datacite"}
    return ToolResult(format_papers(f"Registered metadata for DOI {d} ({paper['source']}):", [paper], "lookup_doi"),
                      data=paper)
