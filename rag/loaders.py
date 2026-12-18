"""Turn a file or URL into sections: text plus where it came from (page, heading path)."""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from core.exceptions import MissingDependencyError, ToolError

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".log", ".py", ".yaml", ".yml", ".tex", ".csv", ".json"}
MARKITDOWN_SUFFIXES = {".docx", ".pptx", ".xlsx", ".xls", ".html", ".htm", ".epub", ".ipynb", ".xml"}
SUPPORTED = TEXT_SUFFIXES | MARKITDOWN_SUFFIXES | {".pdf"}


@dataclass
class Section:
    text: str
    page: int | None = None
    headings: list[str] = field(default_factory=list)


@dataclass
class LoadedDocument:
    source: str            # file URI or http(s) URL
    title: str
    sha256: str
    sections: list[Section]
    kind: str              # pdf | markdown | text


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pdf_sections(data: bytes) -> tuple[list[Section], str]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as e:
        raise ToolError(f"Not a readable PDF ({type(e).__name__}).") from e
    sections = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(Section(_fix_pdf_text(text), page=i))
    if not sections:
        raise ToolError("The PDF has no text layer (scanned pages); run OCR first.")
    meta_title = ""
    try:
        meta_title = (reader.metadata.title or "").strip() if reader.metadata else ""
    except Exception:
        pass
    return sections, meta_title


def _fix_pdf_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)              # ligatures: "ﬁ" -> "fi", so "modiﬁcation" is searchable
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # hyphenation at line ends
    text = re.sub(r"(?<![.!?:;\n])\n(?!\n|[-*•\d]+[.)]?\s)", " ", text)  # re-join wrapped lines, keep lists
    return re.sub(r"[ \t]+", " ", text)


def markdown_sections(markdown: str) -> list[Section]:
    """Split Markdown at headings; each section remembers its heading path (e.g. ['Methods', 'Training'])."""
    sections, path, buffer = [], [], []

    def flush():
        text = "\n".join(buffer).strip()
        if text:
            sections.append(Section(text, headings=list(path)))
        buffer.clear()

    in_code = False
    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            flush()
            level = len(match.group(1))
            path[:] = path[: level - 1] + [match.group(2).strip()]
        else:
            buffer.append(line)
    flush()
    return sections


def _markitdown(data: bytes, suffix: str) -> str:
    try:
        from markitdown import MarkItDown, StreamInfo
    except ImportError as e:
        raise MissingDependencyError(f'Reading {suffix} files needs: pip install "markitdown[all]"') from e
    return MarkItDown(enable_plugins=False).convert_stream(io.BytesIO(data),
                                                           stream_info=StreamInfo(extension=suffix)).text_content


def load_bytes(data: bytes, name: str, source: str) -> LoadedDocument:
    suffix = Path(name.split("?")[0]).suffix.lower() or ".html"
    digest = sha256(data)
    if suffix == ".pdf" or data[:5] == b"%PDF-":
        sections, title = _pdf_sections(data)
        return LoadedDocument(source, title or Path(name).stem, digest, sections, "pdf")
    if suffix in TEXT_SUFFIXES:
        text = data.decode("utf-8", "replace")
    elif suffix in MARKITDOWN_SUFFIXES:
        text = _markitdown(data, suffix)
    else:
        raise ToolError(f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(SUPPORTED))}")
    sections = markdown_sections(text) if suffix not in {".py", ".json", ".csv", ".log"} else [Section(text)]
    first_heading = next((s.headings[0] for s in sections if s.headings), "")
    return LoadedDocument(source, first_heading or Path(name).stem, digest, sections,
                          "markdown" if suffix not in {".txt", ".log"} else "text")
