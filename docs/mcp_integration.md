# MCP integration

The agent can use tools from [Model Context Protocol](https://modelcontextprotocol.io) servers next to its native
tools. It does this through smolagents' `MCPClient` (mcpadapt). The Python `mcp` SDK is pinned below version 2, as in
the parent project.

## How it works

1. `config/mcp_servers.yaml` lists the allowed servers. **None is installed by this project, and none starts unless
   it is `enabled: true` and you connect it**: `--mcp NAME` in the CLI, the sidebar or the *MCP servers* tab in the UI.
2. `MCPManager.connect(name)` checks whether the server can start:
   - it is enabled;
   - the required programs (`npx`, `docker`, `uvx`) are on PATH;
   - every `${VAR}` it uses is set;
   - public mode is off, for stdio servers.

   It then opens the connection with `MCPClient(params, adapter_kwargs={"connect_timeout": ...})`.
3. Each tool the server offers is filtered, then registered:
   - `allow_tools` / `deny_tools` filter by name;
   - with `permissions: read_only`, tools whose names look like writes (`create`, `update`, `delete`, `send`, `push`, …) are hidden;
   - each remaining tool is registered as `<server>__<tool>`, so two servers cannot collide, and goes through the same `instrument()` wrapper as native tools (logging, observations, untrusted-output note for non-official servers).
4. Connections stay open for the session and are closed by `disconnect` or at exit (`atexit`).

```powershell
.venv\Scripts\python main.py --list-mcp
.venv\Scripts\python main.py --mcp time --test-tool time__get_current_time --args "{\"timezone\": \"Asia/Tokyo\"}"
.venv\Scripts\python main.py --mcp time -q "What time is it in Tokyo and in New York?"
```

## Configured servers

Commands were checked against each project's README on 2026-12-18.

| Name | Transport | Needs | Status here | Source |
|---|---|---|---|---|
| `time` | stdio, `{python} -m mcp_server_time` | `pip install mcp-server-time` (installed) | **enabled, tested** (connect, call, disconnect in `tests/test_mcp.py`) | modelcontextprotocol/servers |
| `fetch` | stdio, `{python} -m mcp_server_fetch` | `pip install mcp-server-fetch` | disabled | modelcontextprotocol/servers |
| `paper_search` | stdio, `{python} -m paper_search_mcp.server` | `pip install paper-search-mcp` (in the parent venv) | disabled | openags/paper-search-mcp |
| `filesystem` | stdio, `npx -y @modelcontextprotocol/server-filesystem <folder>` | Node.js | disabled; Node is not installed here | modelcontextprotocol/servers |
| `memory` | stdio, `npx -y @modelcontextprotocol/server-memory` | Node.js | disabled | modelcontextprotocol/servers |
| `github` | stdio, `docker run -i --rm -e GITHUB_PERSONAL_ACCESS_TOKEN -e GITHUB_READ_ONLY=1 ghcr.io/github/github-mcp-server` | Docker, PAT | disabled | github/github-mcp-server |
| `github_remote` | streamable-http, `https://api.githubcopilot.com/mcp/readonly` + `Authorization: Bearer` | PAT | disabled | github/github-mcp-server |
| `playwright` | stdio, `npx @playwright/mcp@latest --headless --isolated` | Node.js | disabled | microsoft/playwright-mcp |
| `firecrawl` | streamable-http, `https://mcp.firecrawl.dev/v2/mcp` + Bearer key | `FIRECRAWL_API_KEY` | disabled | firecrawl/firecrawl-mcp-server |
| `tavily` | streamable-http, `https://mcp.tavily.com/mcp/?tavilyApiKey=...` | `TAVILY_API_KEY` | disabled | tavily-ai/tavily-mcp |
| `arxiv` | stdio, `uvx arxiv-mcp-server --storage-path ...` | uv | disabled | blazickjp/arxiv-mcp-server |
| `google_workspace` | streamable-http, `http://localhost:8000/mcp` after `uvx workspace-mcp --transport streamable-http --tool-tier core --read-only` | uv, Google OAuth client | disabled | taylorwilsdon/google_workspace_mcp |

The server list was built from [awesome-mcp-servers](https://github.com/punkpeye/awesome-mcp-servers) (MIT) and the
official servers. Official and vendor servers were preferred. For each, the configuration comes from the server's
own README, never from the list. One of those READMEs contained instructions addressed to AI agents; they were
treated as text and not followed.

## Adding a server

```yaml
servers:
  my_server:
    enabled: false              # turn on after you have reviewed it
    transport: stdio            # or streamable-http / sse
    command: "{python}"         # {python} = this venv; {project} = project folder
    args: ["-m", "my_mcp_server"]
    env: {MY_KEY: "${MY_KEY}"}  # never write the key itself here
    category: research          # where its tools appear
    permissions: read_only      # hides write-like tools
    allow_tools: [search]       # optional allowlist
    trust: community
    source: https://github.com/...
    description: What it does.
```

Then run `python main.py --list-mcp` to see why it is or is not ready, and `--mcp my_server --list-tools` to see what
it registers.

## Security notes

- An MCP server runs with your user's rights, so only enable servers you have reviewed. The registry never installs or downloads a server by itself.
- Public mode (Spaces, `--share`) refuses stdio servers and the UI's connect buttons.
- Output from community servers is marked as untrusted, like web pages.
- A `read_write` server's write tools are marked as external writes and wait for your approval like native write tools.
