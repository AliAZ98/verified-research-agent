"""PubMed through NCBI E-utilities (keyless: 3 requests/s; NCBI_API_KEY raises it to 10/s).
Reference: agno pubmed.py (same esearch + efetch flow). Docs: https://www.ncbi.nlm.nih.gov/books/NBK25501/"""

from __future__ import annotations

import os
from xml.etree import ElementTree

from core import http
from core.exceptions import EmptyResultError
from core.observation import ToolResult
from core.tool_registry import agent_tool
from tools._util import clamp
from tools.research._papers import format_papers

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _key() -> dict:
    key = os.environ.get("NCBI_API_KEY")
    return {"api_key": key} if key else {}


def parse_pubmed_xml(xml_text: str) -> list[dict]:
    root = ElementTree.fromstring(xml_text)
    papers = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//PMID")
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        abstract = " ".join("".join(t.itertext()) for t in art.findall(".//Abstract/AbstractText"))
        authors = [f"{a.findtext('ForeName', '')} {a.findtext('LastName', '')}".strip()
                   for a in art.findall(".//AuthorList/Author") if a.findtext("LastName")]
        year = art.findtext(".//JournalIssue/PubDate/Year") or (art.findtext(".//JournalIssue/PubDate/MedlineDate")
                                                                or "")[:4]
        doi = next((i.text for i in art.findall(".//ArticleIdList/ArticleId") if i.get("IdType") == "doi"), None)
        pmc = next((i.text for i in art.findall(".//ArticleIdList/ArticleId") if i.get("IdType") == "pmc"), None)
        papers.append({
            "title": title, "abstract": abstract, "authors": authors, "year": year, "doi": doi,
            "venue": art.findtext(".//Journal/Title"), "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "pmid": pmid, "source": "pubmed",
            "pdf_url": f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmc}/" if pmc else None,
        })
    return papers


@agent_tool(category="research", untrusted_output=True, provider="pubmed (ncbi)", tags=["papers", "medical", "biomedical", "pubmed",
            "clinical"], optional_key_env=["NCBI_API_KEY"], reference="agno pubmed.py")
def search_pubmed(query: str, max_results: int = 8, sort: str = "relevance", from_year: int = 0) -> str:
    """Searches PubMed (biomedical and clinical literature, incl. medical imaging) and returns title, authors,
    journal, year, PMID/DOI, PubMed Central link and abstract.

    Args:
        query: PubMed query, e.g. 'conformal prediction AND segmentation'.
        max_results: Number of papers, 1 to 30.
        sort: 'relevance' or 'date' (newest first).
        from_year: Only papers published in or after this year (0 = any).
    """
    term = query + (f" AND {int(from_year)}:3000[dp]" if from_year else "")
    found = http.get_json(f"{EUTILS}/esearch.fcgi", params={"db": "pubmed", "term": term, "retmode": "json",
                                                            "retmax": clamp(max_results, 1, 30),
                                                            "sort": "pub_date" if sort == "date" else "relevance",
                                                            **_key()}, provider="pubmed", cache_ttl=3600)
    ids = found.get("esearchresult", {}).get("idlist", [])
    if not ids:
        raise EmptyResultError(f"PubMed found nothing for '{query}'.")
    xml_text = http.get_text(f"{EUTILS}/efetch.fcgi", params={"db": "pubmed", "id": ",".join(ids), "retmode": "xml",
                                                              **_key()}, provider="pubmed", cache_ttl=86400)
    papers = parse_pubmed_xml(xml_text)
    total = found.get("esearchresult", {}).get("count", "?")
    return ToolResult(format_papers(f"PubMed results for '{query}' ({total} total):", papers, "search_pubmed"),
                      data=papers)
