# 07 · MCP integration

## Learning objectives
- Write a tiny MCP server with the official Python SDK (`FastMCP`).
- Connect it to smolagents with `MCPClient` over stdio and call its tools as ordinary smolagents tools.
- Apply the project's safety rules to MCP tools: namespacing, allowlists, hiding write tools.

## Concept
MCP separates *where a tool runs* from *which agent uses it*. A server is a separate process that lists tools and
runs them on request; the client (smolagents' `MCPClient`, through mcpadapt) turns each one into a `Tool`. Because a
server can do anything your user account can, the project only starts servers that are `enabled: true` in
`config/mcp_servers.yaml`, renames tools to `server__tool`, and hides write-like tools on read-only servers
(`mcp_integration/manager.py`).

## Task
1. In `starter_server.py`, create `FastMCP("research-helpers")` with two tools:
   - `word_count(text: str) -> int`: number of words.
   - `delete_notes(folder: str) -> str`: pretend to delete notes (return a string; do **not** touch the disk). It is
     there so you can watch the read-only filter hide it.
   End the file with `mcp.run()` under `if __name__ == "__main__":` (stdio transport is the default).
2. In `starter.py`, finish:
   - `server_parameters(script)`: `StdioServerParameters(command=sys.executable, args=[script])`.
   - `safe_tools(tools, read_only=True, prefix="helpers")`: rename each tool to `f"{prefix}__{name}"` and, if
     `read_only`, drop tools whose names start with `delete`, `create`, `update`, `send` or `write`.
   - `count_words_via_mcp(text, script)`: open `MCPClient(server_parameters(script))` as a context manager, apply
     `safe_tools`, call `helpers__word_count` and return its result as an `int`.

## Expected behaviour
```python
>>> count_words_via_mcp("conformal prediction for segmentation", "solution_server.py")
4
```

## Hints
- `from mcp.server.fastmcp import FastMCP`, then decorate functions with `@mcp.tool()`; the docstring is the
  description.
- `from smolagents import MCPClient` and `from mcp import StdioServerParameters`.
- `with MCPClient(params) as tools:` gives you the list of tools; the connection closes at the end of the block.
- The project does the same in `mcp_integration/manager.py:adapt_tool`. Try `python main.py --mcp time --list-tools`.
