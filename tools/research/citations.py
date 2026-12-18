"""BibTeX, open-access PDFs and paper downloads.

- BibTeX comes from DOI content negotiation (https://citation.crosscite.org/docs.html): the registration agency
  (Crossref or DataCite) formats it, so authors and venue are never typed by the model. arXiv ids use their DataCite
  DOI 10.48550/arXiv.<id>.
- Open-access PDFs come from Unpaywall (needs only an email, UNPAYWALL_EMAIL), OpenAlex and arXiv.
"""

from __future__ import annotations

import os
import re

from config.settings import PROJECT_ROOT, get_settings
from core import http
from core.exceptions import EmptyResultError, ToolError
from core.observation import ToolResult, cite
from core.permissions import safe_path
from core.tool_registry import agent_tool
from tools.research.crossref import clean_doi


def to_doi(identifier: str) -> str:
    s = identifier.strip()
    m = re.search(r"(\d{4}\.\d{4,5})(v\d+)?", s)
    if m and not s.startswith("10.") and "doi.org/10." not in s:
        return f"10.48550/arXiv.{m.group(1)}"
    return clean_doi(s)


@agent_tool(category="research", provider="doi.org content negotiation", tags=["bibtex", "citation", "reference",
            "doi", "latex"], reference="crosscite.org content negotiation")
def generate_bibtex(identifier: str) -> str:
    """Returns the official BibTeX entry for a paper, produced by its DOI registry (never typed by hand).

    Args:
        identifier: A DOI ('10.1038/...'), a DOI URL, or an arXiv id ('2105.15203').
    """
    doi = to_doi(identifier)
    text = http.get_text(f"https://doi.org/{doi}", headers={"Accept": "application/x-bibtex; charset=utf-8"},
                         provider="doi.org", cache_ttl=86400 * 30).strip()
    if not text.startswith("@"):
        raise ToolError(f"doi.org returned no BibTeX for {doi}.")
    sid = cite(f"https://doi.org/{doi}", f"BibTeX for {doi}", "paper", "doi.org", None, "generate_bibtex")
    return ToolResult(f"[{sid}] BibTeX for {doi}:\n{text}", data=text)


def open_access_links(identifier: str) -> list[tuple[str, str]]:
    """[(pdf_url, how it was found)] from arXiv, Unpaywall and OpenAlex."""
    links = []
    m = re.search(r"(\d{4}\.\d{4,5})(v\d+)?", identifier)
    if m and not identifier.strip().startswith("10.") or "arxiv" in identifier.lower():
        aid = m.group(1) if m else ""
        if aid:
            links.append((f"https://arxiv.org/pdf/{aid}", "arXiv"))
    try:
        doi = to_doi(identifier)
    except ToolError:
        return links
    email = os.environ.get(get_settings().tools.get("research", {}).get("unpaywall_email_env", "UNPAYWALL_EMAIL"))
    if email:
        try:
            u = http.get_json(f"https://api.unpaywall.org/v2/{doi}", params={"email": email}, provider="unpaywall",
                              cache_ttl=86400)
            for loc in u.get("oa_locations") or []:
                if loc.get("url_for_pdf"):
                    links.append((loc["url_for_pdf"], f"Unpaywall ({loc.get('host_type')}, {loc.get('version')})"))
        except ToolError:
            pass
    try:
        w = http.get_json(f"https://api.openalex.org/works/doi:{doi}", provider="openalex", cache_ttl=86400)
        for loc in w.get("locations") or []:
            if loc.get("is_oa") and loc.get("pdf_url"):
                links.append((loc["pdf_url"], f"OpenAlex ({(loc.get('source') or {}).get('display_name') or 'repository'})"))
    except ToolError:
        pass
    return list(dict.fromkeys(links))


@agent_tool(category="research", provider="unpaywall | openalex | arxiv", tags=["pdf", "open access", "full text",
            "download"], optional_key_env=["UNPAYWALL_EMAIL"], reference="public-apis: Unpaywall, OpenAlex")
def find_open_access_pdf(identifier: str) -> str:
    """Finds legal open-access PDF links for a paper (arXiv, publisher open access, institutional repositories).

    Args:
        identifier: A DOI, DOI URL or arXiv id.
    """
    links = open_access_links(identifier)
    if not links:
        raise EmptyResultError(f"No open-access PDF found for {identifier}. Only the abstract may be available.")
    lines = [f"Open-access PDFs for {identifier}:"]
    for url, how in links:
        sid = cite(url, f"Open-access PDF ({how})", "snippet", how, None, "find_open_access_pdf")
        lines.append(f"[{sid}] {url} — {how}")
    lines.append("Read one with read_pdf(url) or download it with download_paper_pdf.")
    return ToolResult("\n".join(lines), data=links)


@agent_tool(category="research", provider="http", tags=["pdf", "download", "paper", "save"], writes_local=True,
            risk_level="medium")
def download_paper_pdf(url_or_identifier: str, filename: str = "") -> str:
    """Downloads a paper's PDF into workspace/papers and returns the local path (for read_pdf). Accepts a direct
    PDF URL, a DOI or an arXiv id (then the first open-access link is used).

    Args:
        url_or_identifier: Direct PDF URL, DOI or arXiv id.
        filename: Optional file name; by default it is derived from the URL.
    """
    target = url_or_identifier.strip()
    if not target.startswith("http"):
        links = open_access_links(target)
        if not links:
            raise EmptyResultError(f"No open-access PDF for {target}.")
        target = links[0][0]
    response = http.request("GET", target, headers={"Accept": "application/pdf"}, cache_ttl=0, timeout=60)
    if not response.content.startswith(b"%PDF"):
        raise ToolError(f"{target} did not return a PDF (maybe a login or landing page).")
    folder = PROJECT_ROOT / get_settings().tools.get("research", {}).get("pdf_dir", "workspace/papers")
    name = filename or re.sub(r"[^\w.\-]+", "_", target.rstrip("/").rsplit("/", 1)[-1])[:80]
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    path = safe_path(folder / name, write=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    sid = cite(target, f"PDF {name}", "read", "download", None, "download_paper_pdf")
    return ToolResult(f"[{sid}] Saved {len(response.content) / 1e6:.1f} MB to {path}", data=str(path))
