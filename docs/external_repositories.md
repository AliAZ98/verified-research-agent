# External repositories used as references

The brief named three repositories. They were cloned to a scratch folder and read on 2026-12-17/18. **No code was
copied.** They were used as references for tool design, for the list of APIs and for the list of MCP servers. The
tools here are new implementations on smolagents. The project uses smolagents only; it does not use Agno,
LangChain or CrewAI.

| Repository | Commit read | License | What it was used for |
|---|---|---|---|
| [agno-agi/agno](https://github.com/agno-agi/agno) `libs/agno/agno/tools/` | `913d32f` (2026-12-17) | Apache-2.0 | Tool interface ideas: which arguments each tool exposes, how errors are returned, toolkits grouped by service, separate read and write functions, shared Google OAuth credentials. 162 tool modules were surveyed; the ones below shaped specific tools. |
| [public-apis/public-apis](https://github.com/public-apis/public-apis) | `aadbc8c` (2026-12-18) | MIT | Choosing keyless, HTTPS, CORS-friendly data sources (weather, currency, holidays, countries, geocoding, science). Each pick was then checked against the provider's own docs. |
| [punkpeye/awesome-mcp-servers](https://github.com/punkpeye/awesome-mcp-servers) | `b4ccec3` (2026-12-17) | MIT | Finding MCP servers in each category. The configuration of each server in `mcp_servers.yaml` comes from that server's own README, never from the list. |

## agno modules that informed specific tools

| agno module | Our tool(s) | What we took |
|---|---|---|
| `duckduckgo.py` | `web_search`, `search_news`, `search_images`, `search_videos` | DDGS text, news, images and videos; `max_results` and region arguments |
| `searxng.py` | `web_search` fallback, image and video search | SearXNG JSON API parameters and categories |
| `arxiv.py` | `search_arxiv`, `read_pdf` | search, then read PDF text |
| `pubmed.py` | `search_pubmed` | esearch then efetch XML |
| `github.py` | `search_github_repositories`, `get_github_repository`, `get_github_readme`, `github_my_issues`, `github_create_issue` | read and write split; write tools kept separate |
| `wikipedia.py` | `search_wikipedia` | |
| `calculator.py`, `python.py` | `calculate`, `run_python_sandboxed` | we use a safe AST evaluator and a separate interpreter instead of `exec` |
| `google/` (gmail, calendar, drive, sheets) | `tools/applications/google_workspace.py`, `_google.py` | scopes per service, one token file |
| `notion.py`, `slack.py`, `discord.py` | `tools/applications/messaging.py` | |
| `csv_toolkit.py`, `pandas.py`, `duckdb.py`, `postgres.py` | `read_csv`, `describe_dataframe`, `sqlite_query`, `sql_database_query` | read-only query tools with row limits |
| `docling.py`, `newspaper4k.py` | `read_document`, `extract_webpage_content` | we use MarkItDown (MIT) and BeautifulSoup/markdownify |

## public-apis entries used

| Category in public-apis | API | Tool |
|---|---|---|
| Weather | Open-Meteo | `get_current_weather`, `get_weather_forecast` |
| Geocoding | Nominatim; Open-Meteo geocoding | `get_geolocation` |
| Currency Exchange | Frankfurter | `get_exchange_rate` |
| Calendar | Nager.Date | `get_public_holidays` |
| Geocoding / Open Data | REST Countries (now v5, needs a free key) | `get_country_info` |
| Science & Math / Open Data | arXiv, Crossref, OpenAlex, Semantic Scholar, Unpaywall, Wikipedia | research tools |
| Health | NCBI E-utilities (PubMed) | `search_pubmed` |
| Development | GitHub, Hugging Face | code and model tools |

## MCP servers chosen from awesome-mcp-servers and the official servers

`time`, `fetch`, `filesystem` and `memory` (modelcontextprotocol/servers); `github` and `github_remote`
(github/github-mcp-server); `playwright` (microsoft/playwright-mcp); `firecrawl` (firecrawl/firecrawl-mcp-server);
`tavily` (tavily-ai/tavily-mcp); `arxiv` (blazickjp/arxiv-mcp-server); `google_workspace`
(taylorwilsdon/google_workspace_mcp); and `paper_search` (openags/paper-search-mcp, already used by the parent
project). Official and vendor-maintained servers were preferred. Every server is disabled except `time`, which runs
from this venv with no network access.

## Ali's own code reused

| From | To |
|---|---|
| `E:\Research_agent\app.py` `find_person` (OpenAlex, same-name safeguards) | `find_researcher` |
| `E:\Research_agent\app.py` `read_web_page` | `visit_webpage`, `extract_webpage_content` |
| `E:\Research_agent\app.py` OpenAlex search | `search_openalex` |
| `E:\Research_agent\app.py` anti-hallucination rules | `prompts/system_prompt.yaml`, `prompts/research_prompt.yaml` |
| HF Space `AliAz98/First_agent_template` (`get_current_time_in_timezone`, DuckDuckGo, VisitWebpage, `HfApiModel` Qwen2.5-Coder-32B) | `get_current_datetime` / `convert_timezone`, `web_search`, `visit_webpage`, model `hf-qwen2.5-coder-32b` |
