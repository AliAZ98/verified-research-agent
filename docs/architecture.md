# Architecture

## One request, step by step

```mermaid
sequenceDiagram
    participant U as User (CLI / UI)
    participant S as AgentSession
    participant T as ToolSelector
    participant A as VerifiedCodeAgent
    participant X as Tools (native + MCP)
    participant V as Verifier
    U->>S: run(task, RunOptions)
    S->>S: build model, connect requested MCP servers
    S->>T: select(task, profile)
    T-->>S: 3–10 tools (+ find_tools / load_tool)
    S->>A: build_agent(tools, prompt, final_answer_checks=[verify])
    loop up to max_steps, within time_budget_seconds
        A->>A: model writes Python (Thought + <code>)
        A->>X: code calls tools
        X-->>A: text with [S#] source ids (recorded as Observations)
        A-->>U: step event (code, observations, tokens, time)
    end
    A->>V: final_answer(...) → check
    V-->>A: rejected (problems) → another step, or accepted
    S->>V: annotate(answer) with Sources + Verification notes
    S-->>U: run_finished (answer, report, observations, sources)
```

## Modules

| Layer | File | Responsibility |
|---|---|---|
| Settings | `config/settings.py`, `config/*.yaml` | One `Settings` object: agents, models, tools, permissions, MCP servers. Loads `.env` (does not override real environment variables). |
| Registry | `core/tool_registry.py` | `@agent_tool` turns a documented function into a smolagents `Tool` and a `ToolSpec` with metadata (category, provider, keys, dependencies, risk, writes). `ToolRegistry.default()` discovers every module under the configured packages. Each tool's `forward` is wrapped by `instrument()`, which applies the policy check, the confirmation, timing, logging, truncation, the untrusted-content note and the observation record. |
| Selection | `core/tool_selector.py` | `keyword` (name, tag and description scores plus category hints and synonyms), `category`, `semantic` (sentence-transformers, optional), `llm` (asks the model to choose from the catalog), `manual`, `all`. Only enabled and available tools are candidates. Profiles add `always` tools and `boost_tags`. `find_tools` and `load_tool` let the agent add tools in the middle of a run. |
| Agent | `agents/agent_factory.py`, `agents/code_agent.py` | Builds a `CodeAgent` with the profile prompt (`prompts/*.yaml`), `final_answer_checks`, the local executor (timeout, import allowlist) and a step callback. The callback emits events and stops the run on a Stop request or when the time budget runs out. |
| Models | `agents/model_factory.py` | Builds a model from `config/models.yaml`: Ollama, vLLM, LM Studio and other OpenAI-compatible servers, HF Inference, OpenAI, Gemini, Anthropic (through LiteLLM) or local transformers. |
| Observation | `core/observation.py` | `RunContext` (per request): sources with ids S1, S2, … deduplicated by URL; snippets are upgraded when the page is read; observations; events. `ToolResult` is a `str` that also carries structured `.data`. |
| Verification | `core/verification.py` | Checks for unknown citations, invented URLs and DOIs, unseen arXiv ids, missing citations (strict in profiles with `require_citations`: research and knowledge), snippet-only evidence, current-information requests answered without a tool that could know, failed tools and numeric conflicts. It also compares claims with their sources (next row). It rejects an answer at most `max_answer_rejections` times, then accepts it with notes. An answer written at the step limit or when time runs out gets the same check. |
| Claims | `core/claims.py` | Compares the numbers and the subject of each claim with the source it cites; see [What the claim check does](#what-the-claim-check-does). |
| HTTP | `core/http.py` | One session with timeouts and retries with backoff. 429 responses honour Retry-After up to 30 seconds; a server that asks for more or keeps refusing is not asked again for 1 to 10 minutes. Waits end with Stop and with the time budget. Writes (POST) are not repeated when they may have worked. Errors are mapped to `ProviderUnavailableError`, `RateLimitError` or `ToolError`. A SQLite GET cache is used, but never for requests that carry secrets. Localhost and private addresses are refused, also after a redirect. |
| Permissions | `core/permissions.py` | `safe_path` applies folder roots and blocked patterns. `check_tool` covers public mode, the Python switch and read-only applications. `ConfirmationManager` holds the pending approvals. |
| MCP | `mcp_integration/` | `mcp_servers.yaml` sets which servers are allowed. smolagents `MCPClient` (stdio or streamable-http) connects them. Tools are namespaced `server__tool` and filtered (allow, deny, and read-only write detection). Connections are shut down at exit. |
| Memory | `core/memory.py` | The conversation context (last 6 turns). SQLite `cache/memory.sqlite` stores sessions, messages, tool executions and facts. Text is redacted and old rows are removed after the retention period. |
| Logging | `core/logging_setup.py` | JSON lines in `logs/agent.jsonl` (rotating, with retention). Secrets are redacted by value and by pattern. |
| Interfaces | `interfaces/cli.py`, `interfaces/gradio_app.py`, `interfaces/doctor.py` | CLI flags and REPL, the web UI, and an environment report. |

## Events

Each `RunContext.emit()` event reaches every listener. The CLI prints them, and the UI's monitor table and
architecture view are both built from them.

| Event | Payload | Lights up |
|---|---|---|
| `run_started` | task, profile, model | User Request |
| `mcp_connected` | server | MCP Manager, Tool Registry |
| `tools_selected` | mode, tools with reasons | Tool Registry, Dynamic Tool Selection |
| `step` / `plan` | code, observations, error, tokens, seconds | Smolagents CodeAgent |
| `tool_called` / `tool_finished` | tool, category, arguments, success, sources | the tool's category (+ MCP Manager for `server__tool`) and Observation & Verification |
| `tool_loaded` | tool | CodeAgent |
| `verification` | ok, problems, doubts, warnings, sent_back | Observation & Verification |
| `final_answer` / `run_finished` | answer, report, summary, observations, sources | Final Answer |
| `error` | message | (red highlight) |

## What the claim check does

The check compares an answer with the text that the tools returned. It never deletes anything, and an error in the check
never costs you the answer.

It often doubts correct claims, so by default its findings are **only notes** below the answer, under "Worth checking". The
setting `claim_check` in `config/agents.yaml` has three values:

- `notes` (default): the answer is neither changed nor sent back because of a finding.
- `send_back`: findings go back to the agent, as the table shows. In tests, the rewrite sometimes removed correct facts.
- `off`: no comparison.

Unknown source ids, invented links and missing citations are sent back in every mode.

| Finding | With `send_back` |
|---|---|
| A cited claim has a number that no tool result, request or calculation gives | Problem: sent back (at most `max_answer_rejections` times), then marked behind the claim |
| The cited source does not give a future year that the claim predicts ("collapse in 2057") | Doubt |
| The same without a citation, in profiles with `require_citations` | Doubt |
| The cited source does not give the number, or gives it with another unit | Doubt |
| "Best", "highest" or "longest" value, while a source has a better one | Doubt |
| The cited source is about another subject | Doubt. One short question to a local model; never asked on a paid service |

With `send_back`, doubts are sent back once and then listed in the verification notes. Rounding, unit prefixes such as
"84.6 million", powers of ten, °C and °F, miles, feet, pounds and inches, units of time, mass and length, and sums,
differences and ratios of numbers in the same claim are accepted. So are other forms of what the source says: "one third" is
33%, "9 out of 10" is 90%, a hazard ratio of 0.75 is 25% less, "from 72.5 to 60" is a fall of 12.5, and 1990 to 2022 is 32
years. Numbers in names and labels (COVID-19, Table 14) are not claims. A result of the agent's own code counts only if every number that the agent typed into the calculation is known from a tool result or your
request; printing a number does not make it evidence.

**What it cannot do.** It compares numbers and subjects; it does not prove claims. It misses a wrong statement without a
number or name, a reversed finding, a right number in the wrong place, and errors in the source itself. Whole numbers up to
12 and years that are not in the future are not checked. The more forms are accepted, the more often a wrong number is right by
chance. The question about the subject works for English answers. A correct number can be doubted when the agent converted
another unit (such as kelvin or cents), calculated outside its code or used a number that you did not give.

## Pages that check for robots

Some sites answer programs with a CAPTCHA. Such a page is an error, not a source, and the agent does not try to pass the
check. PubMed Central, PubMed and ClinicalTrials.gov pages are read through their official APIs (`tools/_open_records.py`),
and the source keeps the link of the page.

## Concurrency

The UI can serve several browser sessions, and each one has its own `AgentSession`. Only one agent runs at a time per
process (`_run_lock`), because tools record into the current `RunContext`. This uses a context variable with a
process-wide fallback, since smolagents may run tool code in another thread.

## Relation to the earlier agent

This project grew out of a single-file agent by the same author and reuses its ideas and code as follows:

- `find_person` became `find_researcher`, keeping the same-name safeguards.
- `read_web_page` became `visit_webpage` and `extract_webpage_content`.
- OpenAlex search became `search_openalex`.
- Its anti-hallucination rules are now in `prompts/system_prompt.yaml` and `prompts/research_prompt.yaml`.

The Hugging Face Space template `AliAz98/First_agent_template` contributed three things:

- the time-zone tool idea;
- the DuckDuckGo and visit-webpage tools;
- the `hf-qwen2.5-coder-32b` model entry.
