# Learning roadmap

This roadmap follows the exercises in `exercises/`. Each stage names the files in this project that show the idea in
working code.

| Stage | Learn | Read in this project | Exercise |
|---|---|---|---|
| 1. Tools | What a tool is to an LLM: a name, a description, a typed schema and a text result. Why docstrings matter. | `tools/custom/example_tool.py`, `core/tool_registry.py` (`agent_tool`) | 01_basic_tools |
| 2. API tools | Calling REST APIs safely: timeouts, retries, rate limits, caching, clear errors. | `core/http.py`, `tools/internet/currency.py`, `tools/internet/weather.py` | 02_api_tools |
| 3. Web search | Search providers and fallbacks; the difference between a snippet and a page you have read; deduplication. | `tools/internet/search.py`, `tools/internet/browser.py` | 03_web_search |
| 4. Documents | Getting text out of PDFs and Office files; picking the relevant passages instead of pasting everything. | `tools/local/documents.py`, `tools/_util.py` (`best_passages`) | 04_document_processing |
| 5. Research agent | Scholarly APIs; citations by source id; evidence labels; never inventing a DOI. | `tools/research/`, `prompts/research_prompt.yaml`, `core/observation.py` (`cite`) | 05_research_agent |
| 6. Tool selection | Why an agent should not see 97 tools at once; keyword, semantic and LLM selection; profiles. | `core/tool_selector.py`, `config/agents.yaml` | 06_dynamic_tool_selection |
| 7. MCP | Using tools that live in another process; stdio vs HTTP; trust and filtering. | `mcp_integration/`, `config/mcp_servers.yaml` | 07_mcp_integration |
| 8. Memory | Conversation context vs persistent history; what to store and what to redact. | `core/memory.py` | 08_memory |
| 9. Multi-tool reasoning | How the CodeAgent chains tools inside one code step; observations and the step loop. | `agents/code_agent.py`, `core/execution_manager.py` | 09_multi_tool_reasoning |
| 10. Evaluation | Measuring an agent: task suites, checking tool use, verifying answers, mocked models for repeatable tests. | `core/verification.py`, `tests/test_end_to_end.py`, `examples/run_examples.py` | 10_agent_evaluation |
| 11. RAG | Chunking, hybrid retrieval (BM25 + embeddings), rank fusion, reranking, measuring retrieval. | `rag/`, `tools/local/knowledge_base.py`, `docs/rag.md` | 11_rag |

## Next steps after the exercises

1. **Evaluate on your own tasks.** Write 20 questions from your research: segmentation papers, datasets, GPU
   questions. Run them with `examples/run_examples.py`-style code against two or three local models and compare
   which tools each one called, how often verification rejected an answer, and how long each took.
2. **Use a stronger sandbox.** Set `executor.type: docker` in `config/agents.yaml` (Docker is installed here) and see
   what changes in the CodeAgent's behaviour.
3. **Use semantic selection.** Install `sentence-transformers`, set `selection.mode: semantic`, and compare the
   selections on the 12 example tasks (`tests/test_selection.py`).
4. **Write a research MCP server.** Expose two of your own tools (e.g. `find_paper_code`, `estimate_model_memory`)
   as an MCP server with the `mcp` SDK's `FastMCP`, and connect it back through `mcp_servers.yaml`.
5. **Fine-tune for tool use.** Collect the run histories in `cache/memory.sqlite` (tool_executions) as data for a
   small model that writes better CodeAgent steps.
6. **Further reading.** The smolagents docs (guided tour, "Building good agents", secure code execution) and the MCP
   specification (modelcontextprotocol.io).
