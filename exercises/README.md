# Exercises

There are eleven progressive exercises. Each folder contains:

- **README.md**: learning objectives, a concept explanation, the task, the expected behaviour and hints.
- **starter.py**: your file to complete. Some folders have a starter server file too.
- **solution.py**: the reference solution. Try the exercise first.
- **test_XX_*.py**: the test cases.

| # | Topic | You build |
|---|---|---|
| 01 | Basic tools | a GPU-memory estimator as a smolagents `@tool` with a proper schema |
| 02 | API tools | a holiday tool on Nager.Date with validation, errors and `[S#]` citations |
| 03 | Web search | provider fallback, URL normalisation, deduplication, domain filters |
| 04 | Document processing | passage splitting, relevance ranking, Markdown outline |
| 05 | Research agent | references from metadata only, citation checks, evidence labels |
| 06 | Dynamic tool selection | a keyword selector with synonyms and profile "always" tools |
| 07 | MCP integration | a FastMCP server, an `MCPClient` round trip, read-only filtering |
| 08 | Memory | a sliding-window memory with redaction |
| 09 | Multi-tool reasoning | a CodeAgent that chains two tools in one step, tested with a scripted model |
| 10 | Agent evaluation | a run scorer, summaries and model comparison |
| 11 | RAG | BM25, reciprocal rank fusion and retrieval metrics (hit@k, MRR) |

## Running the tests

```powershell
cd E:\Research_agent\agent_project
$env:EXERCISE_TARGET = "starter"; .venv\Scripts\python -m pytest exercises\01_basic_tools -q   # your code
Remove-Item Env:EXERCISE_TARGET; .venv\Scripts\python -m pytest exercises -q                    # reference solutions
```

The tests need no internet and no LLM. Exercise 07 starts a small local MCP server process.

The examples use machine learning, computer vision and research topics (GPU memory, segmentation papers, nnU-Net,
MedNeXt), plus everyday information such as holidays, exchange rates and weather. See
[docs/learning_roadmap.md](../docs/learning_roadmap.md) for how each exercise connects to the project's code.
