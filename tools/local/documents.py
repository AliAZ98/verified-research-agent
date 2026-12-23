"""Document processing: PDF, Word, PowerPoint, Excel, CSV, JSON, Markdown, plus Markdown report generation.

Microsoft MarkItDown (pip install "markitdown[pdf,docx,xlsx,pptx]") converts most office formats to Markdown and is
used when installed; pypdf, pandas and the json module are the fallbacks. Your existing agent uses Docling for
high-quality PDF parsing (tables, layout); it is heavier (PyTorch models), so it is an optional extra here.
"""

from __future__ import annotations

import io
import json
import re
from datetime import datetime
from pathlib import Path

from config.settings import get_settings
from core import http
from core.exceptions import MissingDependencyError, ToolError
from core.observation import ToolResult, cite, current_run
from core.permissions import safe_path
from core.verification import cited_ids
from core.tool_registry import agent_tool
from tools._open_records import open_record
from tools._util import best_passages, clamp, cut, html_to_text, refuse_block_page


def pdf_bytes_to_text(data: bytes, first_page: int = 1, last_page: int = 0) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as e:
        raise ToolError(f"Not a readable PDF ({type(e).__name__}).") from e
    pages = reader.pages
    end = len(pages) if not last_page else min(last_page, len(pages))
    parts = []
    for i in range(max(1, first_page) - 1, end):
        text = pages[i].extract_text() or ""
        parts.append(f"--- page {i + 1} ---\n{text.strip()}")
    text = "\n\n".join(parts)
    if not re.search(r"\w{3,}", text):
        raise ToolError("The PDF has no text layer (scanned pages). Use ocr_image on page images, or Docling.")
    return f"({len(pages)} pages)\n" + text


def _address(path_or_url: str) -> str:
    """The path or URL itself, or the address of a source id such as S4."""
    value = path_or_url.strip()
    source = current_run().sources.get(value.upper())
    return source.url if source else value


def _load(path_or_url: str) -> tuple[bytes, str, str]:
    """Return (bytes, name, source url) for a local path inside the allowed folders or an http(s) URL."""
    value = _address(path_or_url)
    if value.startswith(("http://", "https://")):
        response = http.request("GET", value, timeout=60, cache_ttl=86400)
        return response.content, value.rstrip("/").rsplit("/", 1)[-1], value
    file = safe_path(value)
    if not file.is_file():
        raise ToolError(f"{file} does not exist.")
    return file.read_bytes(), file.name, file.as_uri()


@agent_tool(category="local", provider="pypdf", tags=["pdf", "paper", "read", "extract", "text", "methodology"],
            dependencies=["pypdf"], requires_network=False, untrusted_output=True, reference="agno arxiv.py read_arxiv_papers")
def read_pdf(path_or_url: str, looking_for: str = "", first_page: int = 1, last_page: int = 0) -> str:
    """Extracts text from a PDF (local file or URL, e.g. an arXiv PDF link) with page markers. With looking_for,
    returns only the most relevant passages, e.g. 'method architecture loss training details'.

    Args:
        path_or_url: Local path (inside the allowed folders), PDF URL, or a source id such as 'S4'.
        looking_for: Optional words to find the relevant passages; empty returns the text from first_page on.
        first_page: First page to read (1-based).
        last_page: Last page to read (0 = to the end).
    """
    record = open_record(_address(path_or_url))
    data, name, source = (b"", record[0], _address(path_or_url)) if record else _load(path_or_url)
    if record:
        text = f"(official record, not a PDF)\n{record[1]}"
    elif b"%PDF-" not in data[:1024] and re.search(rb"<(!doctype\s+html|html|head|body)\b", data[:4096], re.I):
        title, text, _ = html_to_text(data, source)
        refuse_block_page(source, title, text)
        if len(text.strip()) < 200:
            raise ToolError("This is a web page, not a PDF; use extract_webpage_content.")
        name, text = title or name, f"(web page, not a PDF)\n{text}"
    else:
        text = pdf_bytes_to_text(data, int(first_page), int(last_page))
    sid = cite(source, name, "read" if source.startswith("http") else "local", "pdf", None, "read_pdf")
    body = best_passages(text, looking_for, 9000) if looking_for else cut(text, 15000)
    return ToolResult(f"[{sid}] {name} {text.split(chr(10), 1)[0]}\n\n{body}", data={"text": text, "source": source})


@agent_tool(category="local", provider="markitdown | pypdf | pandas", tags=["document", "word", "docx", "pptx",
            "powerpoint", "excel", "xlsx", "html", "read", "convert", "markdown"], requires_network=False,
            untrusted_output=True, reference="microsoft/markitdown")
def read_document(path_or_url: str, looking_for: str = "") -> str:
    """Reads almost any document as Markdown: PDF, Word (.docx), PowerPoint (.pptx, all slide text), Excel (.xlsx),
    HTML, CSV, JSON, EPUB and more.

    Args:
        path_or_url: Local path (inside the allowed folders), URL, or a source id such as 'S4'.
        looking_for: Optional words to return only the relevant passages.
    """
    record = open_record(_address(path_or_url))
    data, name, source = (b"", record[0], _address(path_or_url)) if record else _load(path_or_url)
    suffix = Path(name).suffix.lower()
    text = record[1] if record else None
    try:
        from markitdown import MarkItDown, StreamInfo

        text = text or MarkItDown(enable_plugins=False).convert_stream(
            io.BytesIO(data), stream_info=StreamInfo(extension=suffix)).text_content
    except ImportError:
        pass
    except Exception as e:
        if suffix not in (".pdf", ".csv", ".json", ".txt", ".md"):
            raise ToolError(f"Could not convert {name}: {type(e).__name__}: {e}") from e
    if text is None:
        if suffix == ".pdf":
            text = pdf_bytes_to_text(data)
        elif suffix in (".csv", ".json", ".txt", ".md", ".log", ".yaml", ".yml"):
            text = data.decode("utf-8", "replace")
        else:
            raise MissingDependencyError(f"Reading {suffix} files needs: pip install \"markitdown[all]\"")
    if source.startswith("http") and suffix != ".pdf":
        refuse_block_page(source, name, text)
    sid = cite(source, name, "read" if source.startswith("http") else "local", "document", None, "read_document")
    body = best_passages(text, looking_for, 9000) if looking_for else cut(text, 15000)
    return ToolResult(f"[{sid}] {name}\n\n{body}", data=text)


@agent_tool(category="local", provider="markitdown", tags=["convert", "markdown", "document", "export", "pptx",
            "docx"], requires_network=False, writes_local=True)
def convert_document_to_markdown(path: str, output_name: str = "") -> str:
    """Converts a document (PDF, DOCX, PPTX, XLSX, HTML ...) to a Markdown file in outputs/converted.

    Args:
        path: Local document path inside the allowed folders.
        output_name: Optional output file name; defaults to the input name with .md.
    """
    text = str(read_document(path_or_url=path))
    text = text.split("\n\n", 1)[1] if "\n\n" in text else text
    out = get_settings().outputs_dir / "converted" / (output_name or Path(path).stem + ".md")
    out = safe_path(out, write=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return f"Converted {path} to {out} ({len(text)} characters)."


@agent_tool(category="local", provider="pandas", tags=["csv", "tsv", "table", "data", "read", "load"],
            dependencies=["pandas"], requires_network=False)
def read_csv(path: str, max_rows: int = 20, separator: str = "") -> str:
    """Loads a CSV/TSV file and shows its shape, columns with types and missing values, and the first rows.

    Args:
        path: Path inside the allowed folders, e.g. 'data/results.csv'.
        max_rows: Number of rows to show, 1 to 200.
        separator: Column separator; empty detects it automatically.
    """
    import pandas as pd

    file = safe_path(path)
    df = pd.read_csv(file, sep=separator or None, engine="python")
    info = "\n".join(f"- {c}: {t}, {df[c].isna().sum()} missing" for c, t in df.dtypes.astype(str).items())
    return ToolResult(f"{file.name}: {df.shape[0]} rows x {df.shape[1]} columns\nColumns:\n{info}\n\n"
                      f"First rows:\n{df.head(clamp(max_rows, 1, 200)).to_markdown(index=False) if _tab() else df.head(clamp(max_rows, 1, 200)).to_string()}",
                      data={"columns": list(df.columns), "rows": len(df)})


def _tab() -> bool:
    import importlib.util

    return importlib.util.find_spec("tabulate") is not None


@agent_tool(category="local", provider="pandas + openpyxl", tags=["excel", "xlsx", "spreadsheet", "sheet", "read"],
            dependencies=["pandas", "openpyxl"], requires_network=False)
def read_excel(path: str, sheet: str = "", max_rows: int = 20) -> str:
    """Reads an Excel workbook: lists its sheets and shows the columns and first rows of one sheet.

    Args:
        path: Path inside the allowed folders.
        sheet: Sheet name; empty means the first sheet.
        max_rows: Number of rows to show, 1 to 200.
    """
    import pandas as pd

    file = safe_path(path)
    book = pd.ExcelFile(file)
    name = sheet or book.sheet_names[0]
    df = book.parse(name)
    return (f"{file.name}: sheets {book.sheet_names}; showing '{name}' ({df.shape[0]} rows x {df.shape[1]} columns)\n"
            f"Columns: {', '.join(map(str, df.columns))}\n\n{df.head(clamp(max_rows, 1, 200)).to_string()}")


@agent_tool(category="local", provider="python json", tags=["json", "read", "config", "data"], requires_network=False)
def read_json(path: str, json_path: str = "") -> str:
    """Reads a JSON file and shows its structure or one part of it.

    Args:
        path: Path inside the allowed folders.
        json_path: Optional dotted path into the data, e.g. 'results.0.metrics' (numbers index lists).
    """
    file = safe_path(path)
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ToolError(f"{file.name} is not valid JSON: {e}") from e
    for key in [k for k in json_path.split(".") if k]:
        try:
            data = data[int(key)] if isinstance(data, list) else data[key]
        except (KeyError, IndexError, ValueError, TypeError) as e:
            raise ToolError(f"'{key}' not found at that level of {file.name}.") from e

    def outline(obj, depth=0):
        pad = "  " * depth
        if depth > 3:
            return [f"{pad}..."]
        if isinstance(obj, dict):
            lines = []
            for k, v in list(obj.items())[:30]:
                kind = type(v).__name__ + (f"[{len(v)}]" if isinstance(v, (list, dict)) else "")
                lines.append(f"{pad}{k}: {kind}" + ("" if isinstance(v, (list, dict)) else f" = {str(v)[:60]}"))
                if isinstance(v, (dict, list)):
                    lines += outline(v, depth + 1)
            return lines
        if isinstance(obj, list) and obj:
            return [f"{pad}[0]: {type(obj[0]).__name__}"] + outline(obj[0], depth + 1)
        return []

    pretty = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    return f"{file.name}{(' -> ' + json_path) if json_path else ''}\nStructure:\n" + "\n".join(outline(data)) + \
        f"\n\nContent:\n{cut(pretty, 8000)}"


@agent_tool(category="local", provider="markdown", tags=["report", "markdown", "write", "save", "summary",
            "literature review", "references"], requires_network=False, writes_local=True)
def generate_markdown_report(title: str, body_markdown: str, filename: str = "", include_sources: bool = True) -> str:
    """Saves a Markdown report to outputs/reports with a title, the date, your text, and a References section built
    from the sources cited as [S#] in the text (titles and URLs come from the tools, never typed by hand).

    Args:
        title: Report title.
        body_markdown: The report body in Markdown, with source ids such as [S3] after claims.
        filename: Optional file name; defaults to the title with the date.
        include_sources: Append the References section.
    """
    run = current_run()
    now = datetime.now()
    lines = [f"# {title}", "", f"*Generated {now:%Y-%m-%d %H:%M} by the smolagents research environment. Evidence "
             f"labels: [paper] stated in the paper, [code] from the repository, [interp] interpretation, "
             f"[unverified] not checked.*", "", body_markdown.strip(), ""]
    cited = cited_ids(body_markdown)
    unknown = [c for c in cited if c not in run.sources]
    if include_sources and cited:
        lines += ["## References", ""]
        for sid in cited:
            if sid in run.sources:
                s = run.sources[sid]
                status = "" if s.verified else " — search snippet, not opened"
                lines.append(f"- **[{sid}]** {s.title or s.url}. {s.url}{f' ({s.published[:10]})' if s.published else ''}"
                             f"{status}")
    if unknown:
        lines += ["", f"> Warning: these citations do not match any retrieved source: {', '.join(unknown)}"]
    name = filename or f"{now:%Y%m%d-%H%M}-" + re.sub(r"[^\w\-]+", "-", title.lower()).strip("-")[:60] + ".md"
    if not name.endswith(".md"):
        name += ".md"
    out = safe_path(get_settings().outputs_dir / "reports" / name, write=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return (f"Report saved to {out} ({len(cited)} cited sources"
            f"{', UNKNOWN citations: ' + ', '.join(unknown) if unknown else ''}).")
