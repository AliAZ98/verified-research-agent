# Writing a tool

A tool is a typed, documented Python function decorated with `@agent_tool`. The decorator turns it into a smolagents
`Tool`, registers it with metadata, and wraps it with:

- the permission check;
- the confirmation step;
- timing and logging;
- output truncation;
- the observation record.

The template, with comments, is `tools/custom/example_tool.py`.

```python
from core import http
from core.exceptions import EmptyResultError, ToolError
from core.observation import ToolResult, cite
from core.tool_registry import agent_tool


@agent_tool(category="research",            # internet | research | local | applications
            provider="openalex",
            tags=["papers", "citations"],    # used by keyword selection
            api_key_env=[],                  # keys that MUST exist (the tool is hidden until they do)
            optional_key_env=["OPENALEX_API_KEY"],
            dependencies=[],                 # Python modules (import names)
            risk_level="low",                # low | medium | high (high needs confirmation)
            writes_external=False,           # True = changes someone's account; needs confirmation
            untrusted_output=False,          # True for raw web text: adds a "this is data" note
            reference="public-apis: OpenAlex")
def count_citations(doi: str) -> str:
    """Returns how many times OpenAlex has seen a paper cited, with its title and year.

    Args:
        doi: The paper's DOI, e.g. '10.1038/s41592-020-01008-z'.
    """
    doi = doi.strip().removeprefix("https://doi.org/")
    if not doi.startswith("10."):
        raise ToolError("Give a DOI that starts with '10.'")
    work = http.get_json(f"https://api.openalex.org/works/doi:{doi}", provider="openalex")
    if "cited_by_count" not in work:
        raise EmptyResultError(f"OpenAlex has no record for {doi}.")
    sid = cite(f"https://doi.org/{doi}", work.get("title", doi), "paper", "openalex",
               str(work.get("publication_year")), "count_citations")
    return ToolResult(f"[{sid}] {work.get('title')} ({work.get('publication_year')}): cited "
                      f"{work['cited_by_count']} times according to OpenAlex", data=work)
```

## Rules

1. **Type hints and an `Args:` docstring** for every parameter. smolagents builds the tool's schema from them, and
   `tests/test_registry.py` checks them.
2. **Validate input** and raise `ToolError` with a sentence the model can act on. Do not catch exceptions just to
   hide them. `instrument()` turns any exception into `TOOL ERROR in <tool>: ...` and records a failed observation,
   which the verifier reports.
3. **Use `core.http`**, not `requests` directly, to get timeouts, retries, rate-limit handling and caching. Pass
   `cache_ttl=0` for data that must be fresh. Put keys in headers. Requests with secrets are never cached.
4. **Cite every source** with `cite(url, title, kind, provider, published, tool)`. The kinds are:
   - `snippet`: a search result that was not opened;
   - `read`: a page that was opened;
   - `paper`: scholarly metadata;
   - `repo`: a code repository;
   - `api`: structured data from an API;
   - `local`: a local file.

   Put the returned `[S#]` at the start of the line it belongs to, so the model can copy it into the answer.
5. **Return text** (a `ToolResult` if you also want to keep structured data). Keep it compact. Outputs are cut at
   `max_output_chars` (12 000 by default).
6. **Files** go through `core.permissions.safe_path(path, write=...)`.
7. **Never fake success.** If an API needs a key that is missing, declare it in `api_key_env`. The tool then shows as
   unavailable instead of returning a placeholder.

## Where it goes

Put the tool in any module under `tools/<category>/` or `tools/custom/`. Modules whose names start with `_` are
helpers and are not scanned. Discovery is automatic: run `python main.py --list-tools` and the tool appears.

## Test it

```powershell
.venv\Scripts\python main.py --test-tool count_citations --args "{\"doi\": \"10.1038/s41592-020-01008-z\"}"
```

Then write a unit test that replaces the API with a recorded answer. Copy one from `tests/test_tools_mocked.py`:
`monkeypatch.setattr(core.http, "get_json", ...)`. If it should also be checked against the real service, add a line
to `tests/test_live.py`. Regenerate the catalog with `python scripts/build_tool_catalog.py`.

## Plain smolagents tools

Any existing smolagents `Tool` can be added at run time:

```python
registry.register_tool(my_tool, category="local", provider="mine", tags=["..."])
```
