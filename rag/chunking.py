"""Structure-aware chunking.

Chunks never cross a section (heading) or page boundary. Inside a section, paragraphs are packed up to
`chunk_chars`; a paragraph that is too long is split at sentences, and a sentence that is too long is cut. Neighbouring
chunks share up to `overlap_chars` of text so that an idea split across a boundary can still be found.

Every chunk gets a contextual header, e.g. "nnU-Net paper > Methods > Preprocessing (p. 4)". The header is indexed with
the text (both for BM25 and the embedding), a cheap form of Anthropic's "contextual retrieval": a chunk that only says
"we resample to the median spacing" is then also found by a query about nnU-Net preprocessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag.loaders import LoadedDocument

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass
class Chunk:
    index: int
    text: str
    header: str
    page: int | None
    section: str
    context: str = ""  # optional LLM-written situating sentence (contextual retrieval)


def _pieces(paragraph: str, limit: int) -> list[str]:
    if len(paragraph) <= limit:
        return [paragraph]
    out = []
    for sentence in _SENTENCE.split(paragraph):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            out.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            out.append(sentence)
    return out


def _tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return "" if overlap <= 0 else text
    tail = text[-overlap:]
    start = re.search(r"(?<=[.!?])\s+", tail)  # start the overlap at a sentence if possible
    return tail[start.end():] if start else tail[tail.find(" ") + 1:]


def split_text(text: str, chunk_chars: int = 1100, overlap_chars: int = 150) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    # (piece, starts_paragraph): sentences of one long paragraph are re-joined with a space, paragraphs with a blank line
    pieces = [(piece, j == 0) for p in paragraphs for j, piece in enumerate(_pieces(p, chunk_chars))]
    chunks, current = [], ""
    for piece, new_paragraph in pieces:
        joiner = "\n\n" if new_paragraph else " "
        candidate = f"{current}{joiner}{piece}" if current else piece
        if current and len(candidate) > chunk_chars:
            chunks.append(current)
            overlap = _tail(current, overlap_chars)
            current = f"{overlap} {piece}".strip() if overlap and len(overlap) + len(piece) < chunk_chars * 1.3 \
                else piece
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def chunk_document(doc: LoadedDocument, chunk_chars: int = 1100, overlap_chars: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in doc.sections:
        headings = section.headings[1:] if section.headings[:1] == [doc.title] else section.headings
        section_path = " > ".join(headings)
        header = doc.title + (f" > {section_path}" if section_path else "")
        if section.page:
            header += f" (p. {section.page})"
        for text in split_text(section.text, chunk_chars, overlap_chars):
            if len(re.findall(r"\w+", text)) < 3:  # page numbers, lone symbols
                continue
            chunks.append(Chunk(len(chunks), text, header, section.page, " > ".join(section.headings)))
    return chunks
