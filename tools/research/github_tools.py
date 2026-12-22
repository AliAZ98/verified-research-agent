"""GitHub REST API (keyless: 60 requests/hour, search 10/minute; GITHUB_TOKEN raises it to 5,000/hour).
Read-only. For write operations use tools/applications/github_app.py (needs confirmation) or the official GitHub MCP
server. Reference: agno github.py (PyGithub-based); here plain REST calls keep the dependency list short.
Docs: https://docs.github.com/en/rest"""

from __future__ import annotations

import base64
import os
import re

from core import http
from core.exceptions import EmptyResultError, ToolError
from core.observation import ToolResult, cite
from core.tool_registry import agent_tool
from tools._util import clamp, clean, cut

API = "https://api.github.com"


def gh_headers() -> dict:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GITHUB_PERSONAL_ACCESS_TOKEN")
    h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def repo_name(value: str) -> str:
    """'https://github.com/owner/repo(.git)' or 'owner/repo' -> 'owner/repo'."""
    m = re.search(r"github\.com[/:]([\w.\-]+)/([\w.\-]+?)(\.git)?(/|$)", value.strip())
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    if re.fullmatch(r"[\w.\-]+/[\w.\-]+", value.strip()):
        return value.strip()
    raise ToolError(f"'{value}' is not a GitHub repository (use 'owner/repo' or its URL).")


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _exact_names_first(query: str, items: list[dict], search) -> list[dict]:
    """Put repositories whose name is one of the searched names first, most stars first.

    GitHub splits 'nnU-Net' into 'nnU' and 'Net' and then misses 'nnUNet', the official repository. So a hyphenated name
    is searched once more without its hyphens."""
    names = {_squash(w) for w in query.split() if len(_squash(w)) > 3} | {_squash(query)}

    def exact(repo: dict) -> bool:
        return _squash(repo["full_name"].split("/")[-1]) in names

    joined = " ".join(w.replace("-", "") for w in query.split() if "-" in w)
    if joined and not any(exact(r) and r["stargazers_count"] >= 100 for r in items):
        try:
            known = {r["full_name"] for r in items}
            items = items + [r for r in search(f"{joined} in:name", "stars").get("items", [])
                             if exact(r) and r["full_name"] not in known]
        except ToolError:
            pass  # the first search already gave an answer
    return sorted(items, key=lambda r: (0, -r["stargazers_count"]) if exact(r) else (1, 0))


@agent_tool(category="research", untrusted_output=True, provider="github", tags=["github", "code", "repository", "implementation"],
            optional_key_env=["GITHUB_TOKEN"], reference="agno github.py search_repositories")
def search_github_repositories(query: str, max_results: int = 8, sort: str = "best", language: str = "") -> str:
    """Searches GitHub repositories and returns name, description, stars, language, license, last update and URL.

    Args:
        query: Search words, e.g. 'MedNeXt segmentation'. GitHub qualifiers work, e.g. 'topic:segmentation stars:>100'.
        max_results: Number of repositories, 1 to 30.
        sort: 'best' (relevance), 'stars' or 'updated'.
        language: Optional programming language filter, e.g. 'python'.
    """
    limit = clamp(max_results, 1, 30)

    def search(text: str, order: str) -> dict:
        q = text + (f" language:{language}" if language else "")
        return http.get_json(f"{API}/search/repositories",
                             params={"q": q, "per_page": limit, "sort": None if order == "best" else order},
                             headers=gh_headers(), provider="github", cache_ttl=1800)

    data = search(query, sort)
    items = data.get("items", [])
    if sort != "updated" and ":" not in query:
        items = _exact_names_first(query, items, search)
        if sort == "stars":
            items = sorted(items, key=lambda r: -r["stargazers_count"])
        items = items[:limit]
    if not items:
        raise EmptyResultError(f"No GitHub repositories match '{query}'.")
    lines = [f"GitHub repositories for '{query}' ({data.get('total_count')} total):"]
    for r in items:
        sid = cite(r["html_url"], r["full_name"], "repo", "github", r.get("pushed_at"), "search_github_repositories")
        lic = (r.get("license") or {}).get("spdx_id") or "no license"
        lines.append(f"[{sid}] {r['full_name']} ★{r['stargazers_count']} — {r.get('language') or '?'}, {lic}, "
                     f"updated {str(r.get('pushed_at'))[:10]}{' (archived)' if r.get('archived') else ''}\n"
                     f"    {r['html_url']}\n    {clean(r.get('description'))[:250]}")
    return ToolResult("\n".join(lines), data=items)


@agent_tool(category="research", untrusted_output=True, provider="github", tags=["github", "repository", "stars", "license", "activity"],
            optional_key_env=["GITHUB_TOKEN"], reference="agno github.py get_repository")
def get_github_repository(repository: str) -> str:
    """Gets details of a GitHub repository: description, owner, stars, forks, open issues, license, topics, default
    branch, creation and last push dates, latest release and top-level files.

    Args:
        repository: 'owner/repo' or the repository URL.
    """
    name = repo_name(repository)
    r = http.get_json(f"{API}/repos/{name}", headers=gh_headers(), provider="github", cache_ttl=1800)
    try:
        files = [f["name"] + ("/" if f["type"] == "dir" else "")
                 for f in http.get_json(f"{API}/repos/{name}/contents", headers=gh_headers(), provider="github",
                                        cache_ttl=1800)]
    except ToolError:
        files = []
    try:
        rel = http.get_json(f"{API}/repos/{name}/releases/latest", headers=gh_headers(), provider="github",
                            cache_ttl=1800)
        release = f"{rel.get('tag_name')} ({str(rel.get('published_at'))[:10]})"
    except ToolError:
        release = "none"
    sid = cite(r["html_url"], r["full_name"], "repo", "github", r.get("pushed_at"), "get_github_repository")
    text = (f"[{sid}] {r['full_name']} — {r['html_url']}\n- Description: {clean(r.get('description'))}\n"
            f"- Owner: {r['owner']['login']} ({r['owner']['type']}); homepage: {r.get('homepage') or 'none'}\n"
            f"- Stars {r['stargazers_count']}, forks {r['forks_count']}, open issues {r['open_issues_count']}, "
            f"watchers {r.get('subscribers_count')}\n- Language: {r.get('language')}; license: "
            f"{(r.get('license') or {}).get('spdx_id') or 'none'}; topics: {', '.join(r.get('topics') or []) or 'none'}\n"
            f"- Created {str(r.get('created_at'))[:10]}, last push {str(r.get('pushed_at'))[:10]}, archived: "
            f"{r.get('archived')}; default branch: {r.get('default_branch')}; latest release: {release}\n"
            f"- Top-level files: {', '.join(files[:40]) or 'unknown'}")
    return ToolResult(text, data=r)


@agent_tool(category="research", untrusted_output=True, provider="github", tags=["github", "readme", "documentation", "code", "results"],
            optional_key_env=["GITHUB_TOKEN"], reference="agno github.py get_file_content")
def get_github_readme(repository: str, looking_for: str = "") -> str:
    """Gets the README of a GitHub repository (installation, usage, reported results, citation). With looking_for,
    returns only the matching passages.

    Args:
        repository: 'owner/repo' or the repository URL.
        looking_for: Optional words to focus on, e.g. 'results dice benchmark'.
    """
    from tools._util import best_passages

    name = repo_name(repository)
    data = http.get_json(f"{API}/repos/{name}/readme", headers=gh_headers(), provider="github", cache_ttl=3600)
    text = base64.b64decode(data.get("content", "")).decode("utf-8", "ignore")
    sid = cite(data.get("html_url") or f"https://github.com/{name}", f"README of {name}", "repo", "github", None,
               "get_github_readme")
    body = best_passages(text, looking_for, 8000) if looking_for else cut(text, 12000)
    return ToolResult(f"[{sid}] README of {name} ({data.get('html_url')}):\n\n{body}", data={"text": text})


@agent_tool(category="research", untrusted_output=True, provider="huggingface papers | github", tags=["code", "implementation", "github",
            "paper", "official", "reproducibility"], optional_key_env=["GITHUB_TOKEN"],
            reference="Hugging Face Papers API (successor of Papers with Code links)")
def find_paper_code(arxiv_id_or_title: str) -> str:
    """Finds code repositories for a paper: the repository linked on its Hugging Face paper page, GitHub links in
    the abstract, and GitHub repositories mentioning its arXiv id or title. Says which links are confirmed by the
    paper and which are only candidates.

    Args:
        arxiv_id_or_title: An arXiv id such as '2105.15203', or the paper title.
    """
    from tools.research.arxiv_tools import arxiv_by_id

    value = arxiv_id_or_title.strip()
    m = re.search(r"(\d{4}\.\d{4,5})", value)
    lines, found = [], []
    title = value
    if m:
        aid = m.group(1)
        try:
            hf = http.get_json(f"https://huggingface.co/api/papers/{aid}", provider="huggingface papers",
                               cache_ttl=86400)
            title = hf.get("title") or title
            if hf.get("githubRepo"):
                sid = cite(hf["githubRepo"], f"Code linked on HF paper page {aid}", "repo", "huggingface papers",
                           None, "find_paper_code")
                lines.append(f"[{sid}] {hf['githubRepo']} — linked on https://huggingface.co/papers/{aid} "
                             f"(listed by the paper page; likely official)")
                found.append(hf["githubRepo"])
            text = hf.get("summary", "")
        except ToolError:
            paper = arxiv_by_id(aid)
            text, title = (paper or {}).get("abstract", ""), (paper or {}).get("title", title)
        for url in sorted(set(re.findall(r"(?:https?://)?github\.com/[\w.\-]+/[\w.\-]+", text))):
            url = url if url.startswith("http") else "https://" + url
            url = url.rstrip(".")
            if url not in found:
                sid = cite(url, f"GitHub link in the abstract of {aid}", "repo", "arxiv", None, "find_paper_code")
                lines.append(f"[{sid}] {url} — mentioned in the paper's abstract (stated by the authors)")
                found.append(url)
    query = f"{m.group(1)}" if m else f"\"{title[:80]}\""
    try:
        data = http.get_json(f"{API}/search/repositories", params={"q": query + " in:readme,description",
                                                                   "per_page": 5, "sort": "stars"},
                             headers=gh_headers(), provider="github", cache_ttl=1800)
        for r in data.get("items", []):
            if r["html_url"] in found:
                continue
            sid = cite(r["html_url"], r["full_name"], "repo", "github", r.get("pushed_at"), "find_paper_code")
            lines.append(f"[{sid}] {r['html_url']} ★{r['stargazers_count']} — candidate: its README/description "
                         f"mentions '{query}' (not confirmed as official)")
    except ToolError as e:
        lines.append(f"(GitHub search failed: {e})")
    if not lines:
        raise EmptyResultError(f"No code found for '{value}'. The paper may have no public implementation.")
    return ToolResult(f"Code for {title}:\n" + "\n".join(lines), data={"title": title, "confirmed": found})
