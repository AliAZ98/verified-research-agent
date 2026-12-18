"""Exercise 05, reference solution."""

from __future__ import annotations

import re

CITATION = re.compile(r"\[(S\d+)\]")
DOI = re.compile(r"10\.\d{4,9}/[^\s\]\),;]+")


def format_reference(paper: dict) -> str:
    if not paper.get("title") or not paper.get("year"):
        raise ValueError("A reference needs at least a title and a year from the source; do not guess them.")
    authors = list(paper.get("authors") or [])
    names = ", ".join(authors[:2]) + (", et al." if len(authors) > 2 else "")
    ref = f"{names} ({paper['year']}). {paper['title']}."
    if paper.get("venue"):
        ref += f" {paper['venue']}."
    if paper.get("doi"):
        ref += f" https://doi.org/{paper['doi']}"
    return ref.strip()


def check_answer(answer: str, sources: dict[str, str]) -> dict:
    cited = list(dict.fromkeys(CITATION.findall(answer)))
    all_urls = " ".join(sources.values()).lower()
    return {
        "unknown_ids": [c for c in cited if c not in sources],
        "unsupported_dois": [d for d in DOI.findall(answer) if d.rstrip(".").lower() not in all_urls],
        "uncited": not cited,
    }


def label_claims(sentences: list[str], cited_kinds: dict[str, str]) -> list[str]:
    labels = []
    for sentence in sentences:
        kinds = {cited_kinds.get(c) for c in CITATION.findall(sentence)} - {None}
        if "paper" in kinds:
            labels.append("[paper]")
        elif "repo" in kinds:
            labels.append("[code]")
        elif kinds and kinds <= {"snippet"}:
            labels.append("[unverified]")
        else:
            labels.append("[interp]")
    return labels
