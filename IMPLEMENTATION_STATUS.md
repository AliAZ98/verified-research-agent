# Implementation status

Use this file to pick the project up again later. It is updated at the end of every phase.

Last update: 2026-12-18. All phases are implemented, plus the RAG knowledge base (phase 10). Public repository: https://github.com/AliAZ98/smolagents-research-agent. Remaining items are listed at the end.

## Environment (checked 2026-12-18)

- **Machine.** Windows 11, RTX 4060 Ti 16 GB, driver 610.88 (supports CUDA up to 13.3).
- **Models.** Ollama runs at 127.0.0.1:11434 with `qwen3.5-research`, `qwen3.5:9b` and `qwen2.5-coder:14b`.
- **Venv.** The project has its own `.venv` with Python 3.12.2. That is the newest CPython on the machine; the only Python 3.11 is the Microsoft Store build.
- **Key packages.** smolagents 1.26.0, mcp 1.30 (pinned below 2), gradio 6.33.1, ddgs 9.16.1, markitdown 0.1.10. The exact versions are in `requirements-lock.txt`.
- **Left untouched:**
  - the parent agent `E:\Research_agent\app.py`, which still serves on port 7870;
  - its `.venv`, including its CPU-only torch;
  - the global Python.

  No torch is installed in this venv.
- **Not installed** (the tools that need them report it): Node/npx, uv, Tesseract, sqlalchemy, the Google API clients, litellm and sentence-transformers.

## Phases

| Phase | State | Result |
|---|---|---|
| 1. Inspection and architecture | done | Inspected the parent project, the HF Space template, 162 agno tool modules, public-apis and awesome-mcp-servers. See `docs/external_repositories.md`. |
| 2. Core agent | done | Built config, the registry, the selector, observation, the verifier, permissions, memory, logging, the execution manager, the model factory, the CLI and `--doctor`. |
| 3. Essential tools | done | 37 tools pass live API tests (`pytest -m network`). |
| 4. Advanced tools | done | Added documents (MarkItDown), data, charts, SQLite, images and ML/CV. The tool catalog is generated from the registry. |
| 5. MCP | done | The MCP manager and 12 configured servers are in place. The `time` server is tested through connect, call and disconnect. |
| 6. Observation and verification | done | Rejected answers go back to the agent, up to 2 times. Tools missing from a run are loaded on demand. |
| 7. Gradio UI | done | Port 7871. Tested in a browser: a chat run, the live architecture view and a tool explorer test call. |
| 8. Applications and memory | done, apps untested | The Google, GitHub, Notion, Slack and Discord tools are written. They stay unavailable without credentials. Only their permission and confirmation checks are tested. |
| 10. RAG knowledge base | done | `rag/`: structure-aware chunking, BM25 + qwen3-embedding hybrid search with RRF, LLM reranking, page citations, evaluation (hit@5 1.00 on the demo set). 4 tools, `knowledge` profile, UI tab, exercise 11. |
| 9. Tests, docs and exercises | done | 143 offline tests, 36 live API tests, 3 live Ollama agent tests, 39 exercise tests. README, 10 docs files, 10 exercises. |

## Verified results

- `pytest`: 206 passed offline in about 30 s (163 project tests + 43 exercise tests).
- `pytest -m network`: 36 passed. Semantic Scholar is skipped when it rate-limits keyless calls (HTTP 429).
- `pytest -m llm`: 5 passed (3 agent runs, real-embedding RAG retrieval, an agent answer from the knowledge base). Ollama `qwen3.5-research` handled the weather, exchange-rate and GPU tasks.
- `pytest exercises`: 39 passed against the reference solutions.
- `python main.py --doctor`: no blocking problems.
- `examples/run_examples.py` ran the 12 brief tasks live with Ollama. Results are in `docs/examples.md` and `outputs/examples/`.

## Problems found and fixed during testing

- **REST Countries.** The keyless v3.1 API was retired. `get_country_info` was ported to v5, which now needs `RESTCOUNTRIES_API_KEY`.
- **ddgs.** Its engines fail at random, and the `wt-wt` region broke its Wikipedia engine. Fixed with:
  - a back-end rotation;
  - a default region of `us-en`;
  - a web-search fallback for `search_news`.
- **SQLite.** `with sqlite3.connect()` never closed the file, which locked it on Windows. Self-closing connections are now in `core/db.py`.
- **Verifier crash.** A crash on uncited answers was fixed: `Source` objects cannot be hashed.
- **GitHub rate limit.** The keyless 403 rate-limit response is now reported as a rate limit that names `GITHUB_TOKEN`.
- **Hugging Face model search.** The library filter used an argument that huggingface_hub 2.x removed; it is now passed as a filter tag.
- **Verifier false positive.** doi.org and arXiv links built from ids a tool returned were flagged as invented; they are now accepted, and invented ones are still flagged.
- **Token counts in logs.** They were redacted as if they were secrets; fixed.
- **CLI `--mcp`.** It started servers that were disabled in the config. It now starts only enabled servers.
- **Tool selection.** Everyday words such as dollar and lira did not reach `get_exchange_rate`. A synonym table was added.

## Remaining work

1. Application tools: test with real accounts. Ali needs to provide the Google OAuth client and tokens for GitHub, Notion and Slack, or a Discord webhook.
2. Optional keys that would improve results: `S2_API_KEY` (Semantic Scholar), `GITHUB_TOKEN` (rate limits) and `RESTCOUNTRIES_API_KEY`.
3. Not run here, because the tools are missing: MCP servers that need Node, uv or Docker images; `ocr_image` (Tesseract); `describe_image` (needs a vision model in Ollama); `sql_database_query` (sqlalchemy).
4. Deploy to the HF Space. This is not done because it would publish code; `app.py` is ready for it.
5. Container sandbox for generated code (`executor.type: docker`). Docker is installed but this path is untested.
