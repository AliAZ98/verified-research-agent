"""Test doubles: a scripted model and a fake HTTP response."""

from __future__ import annotations

import json

from smolagents.models import ChatMessage, MessageRole, Model
from smolagents.monitoring import TokenUsage


class ScriptedModel(Model):
    """Answers with prepared CodeAgent replies, one per step, so an agent run is repeatable without an LLM.

        model = ScriptedModel([
            'Thought: get the weather\\n<code>\\nprint(get_current_weather(city="Istanbul"))\\n</code>',
            'Thought: done\\n<code>\\nfinal_answer("It is 9 C [S1]")\\n</code>',
        ])
    """

    def __init__(self, replies: list[str]):
        super().__init__(model_id="scripted")
        self.replies = list(replies)
        self.calls: list[list] = []

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        self.calls.append(messages)
        if not self.replies:
            text = 'Thought: nothing left\n<code>\nfinal_answer("scripted model ran out of replies")\n</code>'
        else:
            text = self.replies.pop(0)
        return ChatMessage(role=MessageRole.ASSISTANT, content=text, token_usage=TokenUsage(10, 5))


def code(snippet: str, thought: str = "next step") -> str:
    """One CodeAgent reply that runs `snippet`."""
    return f"Thought: {thought}\n<code>\n{snippet}\n</code>"


class FakeResponse:
    def __init__(self, status: int = 200, body=b"{}", headers: dict | None = None, url: str = "https://x.test/"):
        self.status_code = status
        self._body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.headers = headers or {}
        self.url = url
        self.encoding = "utf-8"

    @property
    def content(self):
        return self._body

    @property
    def text(self):
        return self._body.decode()

    def json(self):
        return json.loads(self._body)
