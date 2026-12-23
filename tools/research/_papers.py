"""Shared formatting for paper search results, so every database looks the same to the agent."""

from __future__ import annotations

from core.observation import cite
from tools._util import clamp, clean, key_sentences

def paper_line(p: dict, tool: str, abstract_chars: int = 700) -> str:
    """p: {title, authors(list), year, venue, doi, url, pdf_url, abstract, citations, source, arxiv_id, published}"""
    sid = cite(p.get("url") or (f"https://doi.org/{p['doi']}" if p.get("doi") else ""), clean(p.get("title")),
               "paper", p.get("source", ""), p.get("published") or (str(p["year"]) if p.get("year") else None), tool)
    authors = p.get("authors") or []
    who = ", ".join(authors[:4]) + (" et al." if len(authors) > 4 else "")
    bits = [f"[{sid}] {clean(p.get('title'))}", f"    {who or 'authors unknown'} ({p.get('year') or '?'})"
            + (f" — {p['venue']}" if p.get("venue") else "")]
    ids = []
    if p.get("doi"):
        ids.append(f"DOI {p['doi']}")
    if p.get("arxiv_id"):
        ids.append(f"arXiv {p['arxiv_id']}")
    if p.get("citations") is not None:
        ids.append(f"cited {p['citations']}x")
    if ids:
        bits.append("    " + "; ".join(ids))
    bits.append(f"    {p.get('url', '')}")
    if p.get("pdf_url"):
        bits.append(f"    PDF: {p['pdf_url']}")
    abstract = clean(p.get("abstract"))
    bits.append(f"    Abstract: {key_sentences(abstract, abstract_chars)}" if abstract
                else "    Abstract: not available")
    return "\n".join(bits)


def format_papers(header: str, papers: list[dict], tool: str) -> str:
    room = clamp(8000 // max(1, len(papers)), 500, 2500)  # a long list must stay below the limit for tool output
    return "\n\n".join([header] + [paper_line(p, tool, room) for p in papers])
