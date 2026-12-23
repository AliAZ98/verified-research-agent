# Changelog

## 0.1.0 (2026-12-23)

First release.

**The agent**
- A smolagents `CodeAgent` with 101 tools (web, scholarly, local files, applications), dynamic tool selection, MCP
  servers, a hybrid RAG knowledge base, a Gradio UI and a CLI.
- A verifier that checks sources, links, DOIs and freshness before you see an answer.

**Claims and sources**
- The numbers and the subject of cited claims are compared with the sources (`core/claims.py`). Findings are
  notes below the answer, because many of them are wrong; `claim_check: send_back` in `config/agents.yaml` lets the agent
  rewrite its answer instead. The subject is judged by a local model only.
- A future year in a cited claim ("collapse in 2057") is compared with the source.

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
- Long runs with a local model no longer lose the question. Requests are kept inside the model's context window by
  shortening older tool output; before, Ollama silently cut the oldest messages.
- The answer written at the step limit follows the citation rules, is checked and sent back like any other answer, and
  is never blank. When the time budget ends, the agent answers from the evidence it has.
- An empty model reply is an error the model can read, not a successful step. In its last three steps the agent is told
  to finish (`wrap_up_steps` in `config/agents.yaml`).
- The `research` profile can read web pages, and `read_pdf` accepts a web page. A wrong argument name is corrected for
  tools that only read; otherwise the error lists the real names. HTTP 403 errors say what to do next.
- Logs and approval requests show the correct argument names. Paths and patterns are no longer redacted as if they were
  secrets.
- Verifier: the agent's own search query no longer counts as evidence, group sizes that no tool result states are flagged,
  and the fallback source list shows opened and relevant sources.
- When the agent calls a tool it was not given and the tool is loaded, the model is now told so.
- Group sizes with words in between ("589 early-stage patients") and thousands with spaces are recognised. "Did not find"
  no longer excuses an uncited answer that gives numbers. A link that was searched for and found is not called invented.
- Paper lists show the sentences of an abstract with its results instead of its first 700 characters.
- A page that only checks for robots is an error, not a source. PubMed Central, PubMed and ClinicalTrials.gov links are
  read through their official APIs. HTML error pages are reported by their title.
- An answer that was cut off at the length limit says so. A retry no longer replaces a better answer, and one model timeout
  no longer throws the collected evidence away. A stopped run is not reported as an error.
- Names such as `patValue` are redacted again.
- The claim check marks fewer correct claims: other forms of a number (powers of ten, "one third", "9 out of 10", 24 months for
  two years, a yearly rate) are recognised, a "better value" must belong to the same quantity, and all links to one arXiv
  paper are one source. The price is that a changed number is noticed slightly less often.
- arXiv search: a query that looks like a title is searched as a title first, whole archives such as `physics` work as a
  category, words that arXiv does not index are left out, and when no paper has all words the closest matches are shown
  and marked as such.
- Shortened tool output keeps the sentences with results from the whole page, not only its beginning. Table rows keep their
  header, and a page that was read twice is sent once.
- Stop and the time budget also end waits for rate limits and between retries, and the question to the model about claims.
- A rate limit of up to 60 seconds is waited for while the run has plenty of time left.
- A server that asks for a longer wait or keeps refusing is left alone for 1 to 10 minutes, so the agent moves on to another
  source. `Retry-After` may be a date.
- A POST request that may have worked (timeout, server error) is not sent a second time.
- More robot-check pages are recognised (Client Challenge, ScienceDirect, Radware).
- Group sizes such as "16,000-employee" are no longer called unseen, and percentages are no longer listed as conflicts.
- The tests write to a temporary folder instead of your history and log.

**Known limits**
- Application tools (Google, GitHub issues, Notion, Slack, Discord) are not tested with real accounts.
- The Docker executor is not tested.
- Semantic Scholar and OpenAlex often refuse requests without a key. Free keys help (`.env.example`).
- Answers can still contain wrong or missing facts, above all with a small local model. The notes under "Worth checking"
  are often wrong themselves. Check important facts in the cited sources.
