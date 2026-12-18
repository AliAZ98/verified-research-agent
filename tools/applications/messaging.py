"""GitHub (write), Notion, Slack and Discord through their REST APIs, with tokens from environment variables.

Each tool is unavailable until its token is set, so missing credentials never stop the agent. Every tool that
posts, creates or changes something is `writes_external`: refused while applications.read_only is true, and
otherwise waits for a person's approval for each call. Implemented against the documented APIs; not tested here
without credentials. References: agno slack.py, notion.py, discord.py, github.py.
"""

from __future__ import annotations

import os

from core import http
from core.observation import cite
from core.tool_registry import agent_tool
from tools._util import clamp, clean
from tools.research.github_tools import API as GITHUB_API, gh_headers, repo_name


@agent_tool(category="applications", provider="github", tags=["github", "issues", "notifications", "my repos"],
            api_key_env=["GITHUB_TOKEN"], requires_network=True, untrusted_output=True)
def github_my_issues(state: str = "open", max_results: int = 20) -> str:
    """Lists GitHub issues and pull requests assigned to you or created by you (read-only).

    Args:
        state: 'open', 'closed' or 'all'.
        max_results: Number of items, 1 to 100.
    """
    items = http.get_json(f"{GITHUB_API}/issues", params={"filter": "all", "state": state,
                                                          "per_page": clamp(max_results, 1, 100)},
                          headers=gh_headers(), provider="github", cache_ttl=0)
    lines = []
    for i in items:
        sid = cite(i["html_url"], i["title"], "repo", "github", i.get("updated_at"), "github_my_issues")
        kind = "PR" if i.get("pull_request") else "issue"
        lines.append(f"[{sid}] {i['repository']['full_name']} {kind} #{i['number']}: {i['title']} ({i['state']}, "
                     f"updated {i['updated_at'][:10]})")
    return "\n".join(lines) or "No issues found."


@agent_tool(category="applications", provider="github", tags=["github", "issue", "create", "bug report"],
            api_key_env=["GITHUB_TOKEN"], requires_network=True, writes_external=True, risk_level="high")
def github_create_issue(repository: str, title: str, body: str = "") -> str:
    """Creates an issue in a GitHub repository you can write to. ALWAYS waits for your explicit approval.

    Args:
        repository: 'owner/repo' or its URL.
        title: Issue title.
        body: Issue description in Markdown.
    """
    data = http.post_json(f"{GITHUB_API}/repos/{repo_name(repository)}/issues", {"title": title, "body": body},
                          headers=gh_headers(), provider="github")
    return f"Created issue #{data.get('number')}: {data.get('html_url')}"


def _notion_headers() -> dict:
    return {"Authorization": f"Bearer {os.environ.get('NOTION_TOKEN', '')}", "Notion-Version": "2022-06-28"}


@agent_tool(category="applications", provider="notion", tags=["notion", "notes", "pages", "search", "wiki"],
            api_key_env=["NOTION_TOKEN"], requires_network=True, untrusted_output=True)
def notion_search(query: str, max_results: int = 10) -> str:
    """Searches pages and databases shared with your Notion integration (read-only).

    Args:
        query: Words in the page title.
        max_results: Number of results, 1 to 50.
    """
    data = http.post_json("https://api.notion.com/v1/search", {"query": query, "page_size": clamp(max_results, 1, 50)},
                          headers=_notion_headers(), provider="notion")
    lines = []
    for r in data.get("results", []):
        props = r.get("properties", {})
        title = next((clean("".join(t.get("plain_text", "") for t in p.get("title", [])))
                      for p in props.values() if p.get("type") == "title"), None) or \
            clean("".join(t.get("plain_text", "") for t in r.get("title", []))) or "(untitled)"
        sid = cite(r.get("url", ""), title, "api", "notion", r.get("last_edited_time"), "notion_search")
        lines.append(f"[{sid}] {title} ({r['object']}, edited {r.get('last_edited_time', '')[:10]}) id {r['id']}")
    return "\n".join(lines) or f"Nothing in Notion matches '{query}'."


@agent_tool(category="applications", provider="notion", tags=["notion", "page", "read", "notes"],
            api_key_env=["NOTION_TOKEN"], requires_network=True, untrusted_output=True)
def notion_read_page(page_id: str) -> str:
    """Reads the text blocks of a Notion page (read-only).

    Args:
        page_id: The page id from notion_search.
    """
    data = http.get_json(f"https://api.notion.com/v1/blocks/{page_id}/children", params={"page_size": 100},
                         headers=_notion_headers(), provider="notion", cache_ttl=0)
    lines = []
    for b in data.get("results", []):
        rich = (b.get(b["type"]) or {}).get("rich_text", [])
        text = "".join(t.get("plain_text", "") for t in rich)
        if text:
            lines.append(("- " if "list" in b["type"] else "") + text)
    return "\n".join(lines) or "The page has no text blocks."


def _slack(method: str, payload: dict) -> dict:
    data = http.post_json(f"https://slack.com/api/{method}", payload,
                          headers={"Authorization": f"Bearer {os.environ.get('SLACK_BOT_TOKEN', '')}"},
                          provider="slack")
    if not data.get("ok"):
        from core.exceptions import ToolError

        raise ToolError(f"Slack error: {data.get('error')}")
    return data


@agent_tool(category="applications", provider="slack", tags=["slack", "channels", "messages", "chat"],
            api_key_env=["SLACK_BOT_TOKEN"], requires_network=True, untrusted_output=True)
def slack_read_channel(channel_id: str, max_messages: int = 20) -> str:
    """Reads recent messages from a Slack channel the bot was added to (read-only).

    Args:
        channel_id: Channel id such as 'C0123456789'.
        max_messages: Number of messages, 1 to 100.
    """
    data = _slack("conversations.history", {"channel": channel_id, "limit": clamp(max_messages, 1, 100)})
    return "\n".join(f"{m.get('user', 'bot')}: {m.get('text', '')[:300]}" for m in data.get("messages", [])) or \
        "No messages."


@agent_tool(category="applications", provider="slack", tags=["slack", "send", "post", "message"],
            api_key_env=["SLACK_BOT_TOKEN"], requires_network=True, writes_external=True, risk_level="high")
def slack_post_message(channel_id: str, text: str) -> str:
    """Posts a message to a Slack channel. ALWAYS waits for your explicit approval.

    Args:
        channel_id: Channel id such as 'C0123456789'.
        text: Message text (Slack mrkdwn).
    """
    data = _slack("chat.postMessage", {"channel": channel_id, "text": text})
    return f"Posted to {channel_id} (ts {data.get('ts')})."


@agent_tool(category="applications", provider="discord webhook", tags=["discord", "send", "post", "message"],
            api_key_env=["DISCORD_WEBHOOK_URL"], requires_network=True, writes_external=True, risk_level="high")
def discord_send_message(text: str) -> str:
    """Posts a message to the Discord channel of the configured webhook. ALWAYS waits for your explicit approval.

    Args:
        text: Message text (up to 2000 characters).
    """
    http.request("POST", os.environ["DISCORD_WEBHOOK_URL"], json_body={"content": text[:2000]}, cache_ttl=0,
                 provider="discord")
    return "Message posted to Discord."
