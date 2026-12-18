"""File management inside the approved folders only (permissions.yaml -> filesystem.read_roots / write_roots).

Relative paths start in the workspace folder. There is deliberately no delete tool: moving a file into
workspace/trash is the reversible alternative. Reference for the toolkit split: agno local_file_system.py, file/.
"""

from __future__ import annotations

import fnmatch
import re
import shutil
from datetime import datetime
from pathlib import Path

from config.settings import get_settings
from core.exceptions import EmptyResultError, ToolError
from core.observation import ToolResult, cite
from core.permissions import allowed_roots, safe_path
from core.tool_registry import agent_tool
from tools._util import clamp, cut

TEXT_SUFFIXES = {".txt", ".md", ".py", ".json", ".yaml", ".yml", ".csv", ".tsv", ".log", ".ini", ".toml", ".cfg",
                 ".html", ".xml", ".tex", ".bib", ".rst", ".js", ".ts", ".sh", ".ps1", ".bat", ".sql", ".ipynb"}


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _check_size(path: Path) -> None:
    limit = get_settings().permissions.get("filesystem", {}).get("max_file_size_mb", 50) * 1024 * 1024
    if path.stat().st_size > limit:
        raise ToolError(f"{path.name} is {_size(path.stat().st_size)}, above the {_size(limit)} limit.")


@agent_tool(category="local", provider="filesystem", tags=["files", "folder", "directory", "list"])
def list_files(path: str = ".", pattern: str = "*", recursive: bool = False) -> str:
    """Lists files and folders with size and modification date. Paths are relative to the workspace folder.

    Args:
        path: Folder to list, e.g. '.', 'papers' or an absolute path inside an allowed folder.
        pattern: Glob pattern for names, e.g. '*.pdf'.
        recursive: Also list sub-folders (at most 500 entries).
    """
    folder = safe_path(path)
    if not folder.is_dir():
        raise ToolError(f"{folder} is not a folder.")
    items = folder.rglob(pattern) if recursive else folder.glob(pattern)
    rows = []
    for p in sorted(items)[:500]:
        stat = p.stat()
        kind = "dir " if p.is_dir() else "file"
        rows.append(f"{kind} {_size(stat.st_size) if p.is_file() else '':>8}  "
                    f"{datetime.fromtimestamp(stat.st_mtime):%Y-%m-%d %H:%M}  {p.relative_to(folder)}")
    if not rows:
        return f"{folder} has no entries matching '{pattern}'."
    return f"{folder} ({len(rows)} entries):\n" + "\n".join(rows)


@agent_tool(category="local", provider="filesystem", tags=["files", "tree", "structure", "directory"])
def directory_tree(path: str = ".", max_depth: int = 3) -> str:
    """Shows the folder structure as a tree with file counts, to understand a project or dataset layout.

    Args:
        path: Root folder (relative to the workspace or an allowed absolute path).
        max_depth: How many levels deep to show, 1 to 6.
    """
    root = safe_path(path)
    if not root.is_dir():
        raise ToolError(f"{root} is not a folder.")
    depth_limit = clamp(max_depth, 1, 6)
    lines = [str(root)]

    def walk(folder: Path, prefix: str, depth: int):
        children = sorted(folder.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        dirs = [c for c in children if c.is_dir()]
        files = [c for c in children if c.is_file()]
        for d in dirs[:50]:
            count = sum(1 for _ in d.rglob("*") if _.is_file())
            lines.append(f"{prefix}{d.name}/  ({count} files)")
            if depth < depth_limit:
                walk(d, prefix + "    ", depth + 1)
        if files:
            shown = ", ".join(f.name for f in files[:8])
            lines.append(f"{prefix}{len(files)} files: {shown}{' ...' if len(files) > 8 else ''}")
        if len(lines) > 400:
            raise StopIteration

    try:
        walk(root, "    ", 1)
    except StopIteration:
        lines.append("... (truncated)")
    return "\n".join(lines)


@agent_tool(category="local", provider="filesystem", tags=["files", "read", "text", "open"], untrusted_output=True)
def read_text_file(path: str, start_line: int = 1, max_lines: int = 400) -> str:
    """Reads a text file (code, Markdown, CSV, JSON, logs ...) with line numbers. For PDF, Word, Excel or PowerPoint
    use read_document.

    Args:
        path: File path (relative to the workspace or an allowed absolute path).
        start_line: First line to show (1-based).
        max_lines: Number of lines to show, 1 to 2000.
    """
    file = safe_path(path)
    if not file.is_file():
        raise ToolError(f"{file} does not exist.")
    _check_size(file)
    lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(1, int(start_line))
    chunk = lines[start - 1: start - 1 + clamp(max_lines, 1, 2000)]
    sid = cite(file.as_uri(), file.name, "local", "filesystem", None, "read_text_file")
    body = "\n".join(f"{i:>5}  {line}" for i, line in enumerate(chunk, start))
    more = f"\n... ({len(lines) - start + 1 - len(chunk)} more lines)" if start - 1 + len(chunk) < len(lines) else ""
    return ToolResult(f"[{sid}] {file} ({len(lines)} lines)\n{cut(body)}{more}", data="\n".join(chunk))


@agent_tool(category="local", provider="filesystem", tags=["files", "search", "grep", "find"])
def search_files(text: str, path: str = ".", file_pattern: str = "*", regex: bool = False, max_matches: int = 50) -> str:
    """Searches text inside files (like grep) and returns file, line number and the matching line.

    Args:
        text: The text or regular expression to find.
        path: Folder to search (relative to the workspace or an allowed absolute path).
        file_pattern: Glob for file names, e.g. '*.py' or '*.md'.
        regex: Treat `text` as a regular expression.
        max_matches: Stop after this many matches, 1 to 500.
    """
    root = safe_path(path)
    pattern = re.compile(text if regex else re.escape(text), re.I)
    matches = []
    for file in root.rglob(file_pattern):
        if not file.is_file() or file.suffix.lower() not in TEXT_SUFFIXES or file.stat().st_size > 5_000_000:
            continue
        try:
            for i, line in enumerate(file.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if pattern.search(line):
                    matches.append(f"{file.relative_to(root)}:{i}: {line.strip()[:200]}")
                    if len(matches) >= clamp(max_matches, 1, 500):
                        raise StopIteration
        except StopIteration:
            break
    if not matches:
        raise EmptyResultError(f"'{text}' was not found in {root} ({file_pattern}).")
    return f"{len(matches)} matches in {root}:\n" + "\n".join(matches)


@agent_tool(category="local", provider="filesystem", tags=["files", "write", "save", "create"], writes_local=True)
def write_file(path: str, content: str, overwrite: bool = False, append: bool = False) -> str:
    """Creates or updates a text file inside the workspace or outputs folder.

    Args:
        path: Target path, e.g. 'notes/summary.md' (relative to the workspace) or 'outputs/report.md'.
        content: The text to write.
        overwrite: Replace the file if it exists. Without it, an existing file is never changed.
        append: Add the content to the end of an existing file instead.
    """
    file = safe_path(path, write=True)
    if file.exists() and not (overwrite or append):
        raise ToolError(f"{file} already exists. Pass overwrite=True to replace it or append=True to add to it.")
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "a" if append else "w", encoding="utf-8") as f:
        f.write(content)
    return f"{'Appended' if append else 'Wrote'} {len(content)} characters to {file}"


@agent_tool(category="local", provider="filesystem", tags=["files", "folder", "mkdir", "create"], writes_local=True)
def make_directory(path: str) -> str:
    """Creates a folder (and its parents) inside the workspace or outputs folder.

    Args:
        path: Folder to create, e.g. 'experiments/run1'.
    """
    folder = safe_path(path, write=True)
    folder.mkdir(parents=True, exist_ok=True)
    return f"Folder ready: {folder}"


def _two_paths(source: str, destination: str) -> tuple[Path, Path]:
    src = safe_path(source, write=True)
    dst = safe_path(destination, write=True)
    if not src.exists():
        raise ToolError(f"{src} does not exist.")
    if dst.exists() and dst.is_dir():
        dst = dst / src.name
    if dst.exists():
        raise ToolError(f"{dst} already exists; choose another name.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    return src, dst


@agent_tool(category="local", provider="filesystem", tags=["files", "copy", "duplicate"], writes_local=True)
def copy_file(source: str, destination: str) -> str:
    """Copies a file or folder within the workspace/outputs folders. Never overwrites.

    Args:
        source: Existing file or folder.
        destination: New path, or an existing folder to copy into.
    """
    src, dst = _two_paths(source, destination)
    shutil.copytree(src, dst) if src.is_dir() else shutil.copy2(src, dst)
    return f"Copied {src} -> {dst}"


@agent_tool(category="local", provider="filesystem", tags=["files", "move", "rename"], writes_local=True)
def move_file(source: str, destination: str) -> str:
    """Moves or renames a file or folder within the workspace/outputs folders. Never overwrites. To 'delete', move
    the file into 'trash/'.

    Args:
        source: Existing file or folder.
        destination: New path or new name, or an existing folder to move into.
    """
    src, dst = _two_paths(source, destination)
    shutil.move(str(src), str(dst))
    return f"Moved {src} -> {dst}"


@agent_tool(category="local", provider="filesystem", tags=["files", "where", "allowed", "folders"])
def show_allowed_folders() -> str:
    """Shows which folders the agent may read and write."""
    read = "\n".join(f"- {p}" for p in allowed_roots(False))
    write = "\n".join(f"- {p}" for p in allowed_roots(True))
    return f"Readable folders:\n{read}\nWritable folders:\n{write}\nRelative paths start in {get_settings().workspace_dir}"
