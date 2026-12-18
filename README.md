<div align="center">

# 🔬 Smolagents Research Agent

**A local, modular research agent that writes code, uses 100+ tools, reads your documents, and checks its own answers.**

Built on [smolagents](https://github.com/huggingface/smolagents) `CodeAgent`. It runs on your GPU with
[Ollama](https://ollama.com) and has a dark Gradio UI, a CLI, MCP support and a hybrid RAG knowledge base.

![Python](https://img.shields.io/badge/python-3.10–3.12-3776AB?logo=python&logoColor=white)
![smolagents](https://img.shields.io/badge/smolagents-1.26-FFD21E?logo=huggingface&logoColor=black)
![Gradio](https://img.shields.io/badge/Gradio-6-F97316?logo=gradio&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20%7C%20HF%20%7C%20OpenAI-000000?logo=ollama&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-ready-5aa9ff)
![Tests](https://img.shields.io/badge/tests-206%20offline%20%2B%2041%20live-2ea44f)
![License](https://img.shields.io/badge/license-MIT-blue)

<img src="docs/images/ui-chat.jpg" alt="Chat answering from the local knowledge base, with live architecture view and verified sources" width="880">

</div>

---

## ✨ Why this agent

Most agent demos call a tool and trust the result. This one is built for **research work where citations matter**:

- 🧠 **Code-writing agent.** One `CodeAgent` step can chain several tools in Python. That means fewer LLM turns and fewer chances to lose the thread.
- 🧰 **101 native tools**:

  | Area | Examples |
  |---|---|
  | Web | search with fallbacks, news, page reading, weather, currencies, time |
  | Scholarly | arXiv, OpenAlex, Semantic Scholar, Crossref, PubMed, GitHub, Hugging Face |
  | Local | PDF and Office files, CSV and SQL, charts, images, segmentation metrics, GPU |
  | Apps | Gmail, Drive, Calendar, Notion, Slack, Discord |

- 🎯 **Dynamic tool selection.** Each request gets the 5–12 tools it needs, chosen by keyword, semantic or LLM selection, plus `find_tools` during the run.
- 📚 **Hybrid RAG over your own documents.**
  - Structure-aware chunking.
  - BM25 plus `qwen3-embedding` vectors, combined with reciprocal rank fusion.
  - Reranking by the local LLM.
  - Citations down to the page.
- ✅ **The answer is verified before you see it.** Every `[S#]` must come from a real tool result, and so must every link and DOI. A question about current events must have used an online tool. A failing answer goes back to the agent.
- 🔌 **MCP.** Servers are allow-listed, tools are namespaced, and write tools are hidden on read-only servers.
- 🛡️ **Safe by default:**
  - file access only to approved folders;
  - read-only SQL;
  - no shell tool;
  - Python runs in an isolated subprocess;
  - an approval queue for sending, publishing and deleting;
  - secrets redacted from logs.
- 🎓 **Made for learning.** Eleven exercises with starter code, tests and reference solutions, from a first tool to RAG evaluation.

## 🏗️ Architecture

```mermaid
flowchart LR
    U([User request]) --> SEL[Dynamic tool selection]
    REG[(Tool registry)] --> SEL
    MCP[MCP manager] --> REG
    PY[Python tools] --> REG
    API[External APIs] --> REG
    SEL --> AG{{smolagents CodeAgent}}
    AG --> IT[Internet tools]
    AG --> RT[Research tools]
    AG --> LT[Local tools + RAG]
    AG --> AT[Application tools]
    IT & RT & LT & AT --> OV[Observation & verification]
    OV -- rejected: fix it --> AG
    OV -- verified --> FA([Final answer with sources])
```

The UI's architecture panel lights up these boxes live from the real events of each run. Details are in
[docs/architecture.md](docs/architecture.md).

## 🚀 Quick start

**Requirements**
- Python 3.10–3.12.
- [Ollama](https://ollama.com) with a tool-capable model; Qwen 3.5 9B was used here.
- Optional: an NVIDIA GPU.

```bash
git clone https://github.com/AliAZ98/smolagents-research-agent.git
cd smolagents-research-agent
python -m venv .venv
.venv\Scripts\activate                 # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                   # optional: add any API keys you have

ollama pull qwen3.5:9b                 # the agent's model (any tool-capable model in config/models.yaml)
ollama pull qwen3-embedding:0.6b       # 639 MB, for RAG embeddings (optional)
set AGENT_MODEL=ollama-qwen3.5-9b      # Linux/macOS: export AGENT_MODEL=...  (the shipped default is a custom
                                       # qwen3.5-research Modelfile; set this, or change `default:` in models.yaml)

python main.py --doctor                # shows what works on your machine
python app.py                          # UI on http://127.0.0.1:7871
```

Everything works without API keys. Keys only lift rate limits or turn on optional providers; see
[.env.example](.env.example) and [docs/api_providers.md](docs/api_providers.md).

## 💬 Use it

```bash
python main.py                                            # interactive chat
python main.py -q "What is the weather in Istanbul?"
python main.py --profile research -q "Five recent papers on conformal prediction for medical image segmentation"
python main.py --profile knowledge -q "What loss does the paper in my 'demo' collection use?"
python main.py --list-tools --category research
python main.py --test-tool web_search
python main.py --select "Inspect my GPU" --profile computer_vision   # show the tool choice only
python main.py --mcp time -q "What time is it in Tokyo?"
```

| Profile | For |
|---|---|
| `general` | Everyday questions |
| `internet` | Web, news, weather, money and time |
| `research` | Literature, code and cited reports, with evidence labels |
| `knowledge` | Answering from your own documents (RAG) |
| `coding` | Repositories and Python |
| `data_analysis` | CSV, Excel, SQL and charts |
| `computer_vision` | GPU, PyTorch, datasets and model sizes |
| `productivity` | Connected applications |
| `custom` | Exactly the tools you list |

## 📚 RAG knowledge base

<img src="docs/images/ui-knowledge-base.jpg" alt="Knowledge base tab" width="820">

```bash
python scripts/setup_demo.py           # downloads the nnU-Net paper and indexes it as 'demo'
python -m rag.evaluation --collection demo --questions workspace/demo/rag_eval.json
```

Results on 14 mostly paraphrased questions, run locally on an RTX 4060 Ti:

| Retrieval | hit@1 | hit@5 | MRR | s/query |
|---|---|---|---|---|
| BM25 | 0.71 | 0.93 | 0.80 | 0.00 |
| dense (qwen3-embedding 0.6B) | 0.50 | 0.86 | 0.66 | 0.02 |
| hybrid (RRF) | 0.71 | 0.93 | 0.81 | 0.02 |
| **hybrid + LLM rerank** | **0.79** | **1.00** | **0.88** | 2.1 |

You can add files, folders or URLs (PDF, DOCX, PPTX, XLSX, HTML, Markdown, text) from the UI or with
`kb_add_documents`. Unchanged files are skipped and changed files are re-indexed. The design, its trade-offs and the
settings are in [docs/rag.md](docs/rag.md).

## 🧪 Tested, not just written

```bash
python -m pytest                       # 206 offline tests (163 project + 43 exercises), ~30 s
python -m pytest -m network            # 36 live public-API tests
python -m pytest -m llm                # 5 live agent + RAG runs with Ollama
python examples/run_examples.py        # 12 end-to-end tasks
```

The offline suite uses a scripted model, so agent behaviour is tested repeatably. That covers the verification loop,
recovery when a provider is down, the approval queue, stopping a run, and reranker fallbacks. The tool catalog
([docs/tool_catalog.md](docs/tool_catalog.md)) records for every tool whether it was tested live, offline, mocked or
not yet. The 12 example tasks and their real results, including the failures, are in
[docs/examples.md](docs/examples.md).

## 🗂️ Project layout

```
agents/            CodeAgent with verification, agent factory, model factory (Ollama, HF, OpenAI, LiteLLM, vLLM)
core/              tool registry & selector, observations & sources, verifier, permissions, HTTP layer, memory, logs
rag/               loaders, chunking, BM25, embeddings, SQLite store, hybrid retriever, reranker, evaluation
tools/             internet/ research/ local/ applications/ custom/   (add a module, it is discovered)
mcp_integration/   MCP server registry and manager
interfaces/        CLI, doctor, Gradio UI
config/            YAML: agents & profiles, models, tools, permissions, MCP servers
prompts/           system and research prompts
exercises/         11 hands-on exercises with tests and solutions
docs/              architecture, RAG, tools, providers, MCP, models, security, examples, roadmap
tests/             offline, live-API and live-LLM tests
```

## 🧩 Extend it

**Add a tool.** Write a typed, documented function and decorate it with
`@agent_tool(category=..., tags=..., api_key_env=...)`. Call `cite(url, title, kind)` so the answer can reference it. See
[docs/tool_development.md](docs/tool_development.md).

**Add an MCP server.** Add an entry to `config/mcp_servers.yaml` with `transport`, `command` or `url`, `permissions`
and `allow_tools`, and set `enabled: true` once you trust it. See [docs/mcp_integration.md](docs/mcp_integration.md).

**Change the model.** `config/models.yaml` already lists Ollama, Hugging Face Inference, OpenAI, Anthropic, Gemini,
vLLM, LM Studio and local transformers. See [docs/model_configuration.md](docs/model_configuration.md).

## 🎓 Learn with it

| # | Exercise | # | Exercise |
|---|---|---|---|
| 01 | Basic tools | 07 | MCP integration |
| 02 | API tools | 08 | Memory |
| 03 | Web search with fallbacks | 09 | Multi-tool reasoning |
| 04 | Document processing | 10 | Agent evaluation |
| 05 | A research agent that does not invent papers | 11 | RAG: BM25, fusion, metrics |
| 06 | Dynamic tool selection | | |

Each exercise has objectives, a concept explanation, starter code, tests, hints and a reference solution. Run
`EXERCISE_TARGET=starter pytest exercises/01_basic_tools` to test your own code. The path is in
[docs/learning_roadmap.md](docs/learning_roadmap.md).

## 🛡️ Security

These protections are on by default and each one has a test:

- File tools stay inside `workspace/` and `outputs/`.
- Database access is read-only.
- There is no shell tool, and generated Python runs isolated.
- Web pages and documents are treated as untrusted data.
- Only MCP servers you enable can start.
- Sending, publishing and deleting wait for your approval.

**Public mode** turns on automatically on a Hugging Face Space. It disables code execution, application tools and MCP.

More in [docs/security.md](docs/security.md).

## 🙏 Acknowledgements

- [huggingface/smolagents](https://github.com/huggingface/smolagents): the agent framework.
- [agno-agi/agno](https://github.com/agno-agi/agno), [public-apis/public-apis](https://github.com/public-apis/public-apis) and [punkpeye/awesome-mcp-servers](https://github.com/punkpeye/awesome-mcp-servers) were used as references for the tool and MCP catalog. The code was written for this project; [docs/external_repositories.md](docs/external_repositories.md) maps each module to its reference.
- [Qwen](https://github.com/QwenLM) models via [Ollama](https://ollama.com), and [Microsoft MarkItDown](https://github.com/microsoft/markitdown).

## 📄 License

[MIT](LICENSE)
