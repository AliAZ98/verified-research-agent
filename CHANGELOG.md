# Changelog

## 0.1.0 (2026-12-22)

First release.

**The agent**
- A smolagents `CodeAgent` with 101 tools (web, scholarly, local files, applications), dynamic tool selection, MCP
  servers, a hybrid RAG knowledge base, a Gradio UI and a CLI.
- A verifier that checks sources, links, DOIs and freshness before you see an answer.

**Fixed while preparing the release**
- Verifier: links must match a tool result as a whole, and links from failed calls no longer count. Grouped citations
  such as `[S1, S2]` and `[S1-S3]` are checked.
- Verifier: the `knowledge` profile now needs citations, like `research`. Offline questions and questions about your own
  files are no longer rejected because they contain a year or the word "current".
- `run_python_sandboxed` is off by default, because its code can reach your files and the network.
  `AGENT_ALLOW_PYTHON_TOOL=true` switches it on.
- Web tools refuse localhost and private network addresses, also after a redirect.
- Public mode refuses everything that writes, the knowledge base and details of the computer, and visitors can read only
  the demo files, the docs and their own uploads.
- A knowledge-base upload can no longer leave the workspace through its collection name.
- Approval requests show the full content that will be sent.
- Python 3.10 works again.
- The default model is `qwen3.5:9b`, which anyone can pull with Ollama.
- GitHub search finds official repositories with hyphenated names (nnU-Net).
- Files such as `tokenizer.json` are no longer blocked as secrets.

**Known limits**
- Application tools (Google, GitHub issues, Notion, Slack, Discord) are not tested with real accounts.
- The Docker executor is not tested.
- Semantic Scholar often refuses requests without a key.
- An answer written when the step limit is reached is not sent back for repair. Its problems are listed below it.
