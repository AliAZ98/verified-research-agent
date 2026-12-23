# API providers

Every external service the native tools call is listed here, with what it costs and what it needs. Most were chosen
from [public-apis](https://github.com/public-apis/public-apis) (MIT), using its *Auth*, *HTTPS* and *CORS* columns,
and checked against each provider's own documentation on 2026-12-18.

## Keyless (work out of the box)

| Provider | Used by | Notes |
|---|---|---|
| DuckDuckGo and other engines via `ddgs` 9.16 | `web_search`, `search_news`, `search_images`, `search_videos` | No key, but unofficial. The engines it scrapes fail at random, so `web_search` tries several back-ends, then SearXNG, Tavily and Firecrawl. `search_news` falls back to `web_search`. |
| Open-Meteo forecast and geocoding | `get_current_weather`, `get_weather_forecast`, `get_geolocation` (fallback) | Free for non-commercial use, no key. |
| Nominatim (OpenStreetMap) | `get_geolocation` | Max 1 request/s, a User-Agent is required (a generic one is sent), results are cached for 30 days. |
| Frankfurter (ECB rates) | `get_exchange_rate` | Reference rates, updated on working days around 16:00 CET. Not live market prices; the tool says so. |
| Nager.Date | `get_public_holidays` | |
| Wikipedia / MediaWiki REST | `search_wikipedia` | |
| arXiv API | `search_arxiv`, PDF links | About 1 request every 3 s is polite; results are cached. |
| OpenAlex | `search_openalex`, `find_researcher`, open-access links | Works keyless with a daily budget; `OPENALEX_API_KEY` raises it. |
| Crossref, DataCite, doi.org content negotiation | `search_crossref`, `lookup_doi`, `generate_bibtex` | BibTeX comes from the DOI registry, never from the model. |
| NCBI E-utilities (PubMed) | `search_pubmed`, PubMed links in the page and document tools | 3 requests/s without a key, 10 with `NCBI_API_KEY`. |
| Europe PMC | PubMed Central links in `visit_webpage`, `extract_webpage_content`, `read_pdf`, `read_document` | Full text of open-access articles. Without it the page itself is tried. |
| ClinicalTrials.gov API v2 | ClinicalTrials.gov links in the same tools | Study design, enrollment and posted results. |
| Semantic Scholar Graph API | `search_semantic_scholar`, `get_paper_details`, `get_citations`, `get_references` | Keyless requests share a public pool and often get HTTP 429. A free `S2_API_KEY` fixes that. |
| GitHub REST API | `search_github_repositories`, `get_github_repository`, `get_github_readme`, `find_paper_code` | 60 requests/hour keyless; `GITHUB_TOKEN` raises it to 5 000. |
| Hugging Face Hub API, Papers API | HF search tools, `estimate_model_memory`, `find_paper_code` | `HF_TOKEN` is optional for public repositories. |
| Unpaywall | `find_open_access_pdf` | Needs only a contact email in `UNPAYWALL_EMAIL`; skipped without it. |
| Any web page or RSS feed | `visit_webpage`, `extract_webpage_content`, `read_rss_feed`, `read_pdf` (URL) | The content is treated as untrusted. |

## Need a free account or key

| Provider | Used by | Variable |
|---|---|---|
| REST Countries v5 | `get_country_info` | `RESTCOUNTRIES_API_KEY`. The keyless v3.1 API was retired in 2026 (it now answers `countries.version_deprecated`). |
| Google Workspace (Gmail, Calendar, Drive, Docs, Sheets) | application tools | OAuth client file `credentials/google_client_secret.json`, then `python main.py --google-login` |
| Notion | `notion_search`, `notion_read_page` | `NOTION_TOKEN` (internal integration) |
| Slack | `slack_read_channel`, `slack_post_message` | `SLACK_BOT_TOKEN` |
| Discord | `discord_send_message` | `DISCORD_WEBHOOK_URL` |
| SearXNG (self-hosted) | `web_search` fallback | `SEARXNG_URL` (enable the JSON format in its settings) |

## Paid (with free tiers)

| Provider | Used by | Variable |
|---|---|---|
| Tavily | `web_search` fallback, Tavily MCP | `TAVILY_API_KEY` |
| Firecrawl | `web_search` fallback, Firecrawl MCP | `FIRECRAWL_API_KEY` |
| OpenAI, Anthropic, Google Gemini, HF Inference Providers | models | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN` |

## Adding a provider

Use a free, HTTPS, documented API where you can. Call it through `core.http`. Declare its key in `api_key_env` (or
`optional_key_env`) and list it in this file and in `.env.example`. Never put a key in code, a URL that gets logged,
or a cached request; `core/http.py` skips the cache for any request that carries a secret.
