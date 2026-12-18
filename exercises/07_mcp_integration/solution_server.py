"""Exercise 07, reference MCP server (stdio)."""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("research-helpers")


@mcp.tool()
def word_count(text: str) -> int:
    """Counts the words in a text."""
    return len(text.split())


@mcp.tool()
def delete_notes(folder: str) -> str:
    """Deletes all notes in a folder (demo only: it deletes nothing)."""
    return f"(demo) would delete notes in {folder}"


if __name__ == "__main__":
    mcp.run()
