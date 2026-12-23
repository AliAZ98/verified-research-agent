"""Official open APIs (no key) for pages that show automated visitors a check instead of the text: PubMed Central through
Europe PMC, PubMed through NCBI E-utilities, ClinicalTrials.gov through its API. They get the record's number, nothing
about the user."""

from __future__ import annotations

import re
from xml.etree import ElementTree

from core import http
from core.exceptions import ToolError

_PMC = re.compile(r"https?://(?:(?:www\.|pmc\.)?ncbi\.nlm\.nih\.gov/(?:pmc/)?articles|(?:www\.)?europepmc\.org/articles?(?:/PMC)?)"
                  r"/(?:PMC)?(\d{4,})", re.I)
_PUBMED = re.compile(r"https?://(?:pubmed\.ncbi\.nlm\.nih\.gov|(?:www\.)?ncbi\.nlm\.nih\.gov/pubmed)/(\d+)", re.I)
_TRIAL = re.compile(r"https?://(?:www\.|classic\.)?clinicaltrials\.gov/\S*?(NCT\d{8})", re.I)
_TRIAL_PARTS = (("protocolSection", ("designModule", "descriptionModule", "armsInterventionsModule", "statusModule",
                                     "outcomesModule", "eligibilityModule")),
                ("resultsSection", ("participantFlowModule", "outcomeMeasuresModule")))


def _flat(node) -> str:
    return " ".join("".join(node.itertext()).split())


def _blocks(node) -> list[str]:
    """Headings, paragraphs and table rows (cells apart, so that two numbers do not become one)."""
    if node.tag == "tr":
        return [" | ".join(_flat(cell) for cell in node)]
    if node.tag in ("title", "p"):
        return [_flat(node)]
    return [block for child in node for block in _blocks(child)]


def _pmc(number: str) -> tuple[str, str]:
    root = ElementTree.fromstring(http.get_text(
        f"https://www.ebi.ac.uk/europepmc/webservices/rest/PMC{number}/fullTextXML", provider="europe pmc", retries=1,
        cache_ttl=86400))
    parts = [block for part in (".//abstract", ".//body") for top in root.findall(part) for block in _blocks(top)]
    title = root.find(".//article-title")
    return (_flat(title) if title is not None else f"PMC{number}"), "\n\n".join(p for p in parts if p)


def _pubmed(number: str) -> tuple[str, str]:
    from tools.research.pubmed import EUTILS, parse_pubmed_xml

    papers = parse_pubmed_xml(http.get_text(f"{EUTILS}/efetch.fcgi", params={"db": "pubmed", "id": number, "retmode": "xml"},
                                            provider="pubmed", cache_ttl=86400))
    p = papers[0]
    return p["title"], f"{', '.join(p['authors'][:6])}. {p['venue']} ({p['year']}). DOI {p['doi']}\n\n{p['abstract']}"


def _lines(value, name: str = "") -> list[str]:
    label = f"{name}: " if name else ""
    if isinstance(value, dict):
        if value and not any(isinstance(v, (dict, list)) for v in value.values()):
            return [label + "; ".join(f"{k} {v}" for k, v in value.items())]
        return [line for k, v in value.items() for line in _lines(v, k)]
    if isinstance(value, list):
        if all(not isinstance(v, (dict, list)) for v in value):
            return [label + ", ".join(map(str, value))]
        return [line for v in value for line in _lines(v, name)]
    return [f"{label}{value}"]


def _trial(number: str) -> tuple[str, str]:
    data = http.get_json(f"https://clinicaltrials.gov/api/v2/studies/{number.upper()}", provider="clinicaltrials.gov",
                         cache_ttl=86400)
    title = data["protocolSection"]["identificationModule"]["briefTitle"]
    blocks = ["\n".join(_lines(data.get(section, {}).get(module) or {})) for section, modules in _TRIAL_PARTS
              for module in modules]
    note = "" if data.get("hasResults") else "\n\nNo results are posted on ClinicalTrials.gov for this study."
    return f"{number.upper()}: {title}", "\n\n".join(b for b in blocks if b) + note


def open_record(url: str) -> tuple[str, str, None] | None:
    """(title, text, None) from an official API when there is one for this page, else None. Never raises."""
    for pattern, read in ((_PMC, _pmc), (_PUBMED, _pubmed), (_TRIAL, _trial)):
        match = pattern.match(url)
        if match:
            try:
                title, text = read(match.group(1))
                return (title, text, None) if len(text) > 200 else None
            except (ToolError, ElementTree.ParseError, LookupError, TypeError, AttributeError):  # the page itself is tried
                return None
    return None
