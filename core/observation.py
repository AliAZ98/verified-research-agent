"""Observations: what every tool call produced, in one standard format.

The agent itself only sees text (smolagents tools return strings to the CodeAgent). Behind that text, every call is
recorded here as an `Observation`:

    {
        "success": true,
        "tool_name": "web_search",
        "category": "internet",
        "arguments": {"query": "..."},
        "data": "first 2000 characters of what the tool returned",
        "sources": ["S1", "S2"],
        "timestamp": "2026-12-18T10:00:00+00:00",
        "execution_time": 1.42,
        "error": null,
        "metadata": {...}
    }

Sources (URLs, DOIs, files) get short ids such as S3. Tools register a source with `cite(...)` and print its id next
to the result, so the agent can cite [S3] in its answer and the verifier (core/verification.py) can check that every
citation points to something a tool really returned.

A `RunContext` holds everything that belongs to one request: the observations, the sources, the event stream for
the UI, and the running agent. Tools find the current run with `current_run()`; outside a run (tests, --test-tool)
they get a default context, so tools always work on their own.
"""

from __future__ import annotations

import contextvars
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

# How a source was obtained. Verification treats them differently:
#   snippet  - a search engine's short excerpt; not verified
#   read     - the page or document itself was fetched and read
#   paper    - metadata from a scholarly database (arXiv, Crossref, OpenAlex, ...)
#   repo     - metadata or files from a code host (GitHub, Hugging Face)
#   api      - a structured API answer (weather, exchange rates, ...)
#   local    - a file on this computer
SOURCE_KINDS = ("snippet", "read", "paper", "repo", "api", "local")
VERIFIED_KINDS = {"read", "paper", "repo", "api", "local"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Source:
    id: str
    url: str
    title: str = ""
    kind: str = "snippet"
    provider: str = ""
    published: str | None = None
    tool: str = ""
    retrieved_at: str = field(default_factory=now_iso)

    @property
    def verified(self) -> bool:
        return self.kind in VERIFIED_KINDS

    def to_dict(self) -> dict:
        return {**asdict(self), "verified": self.verified}


class ToolResult(str):
    """A tool's text result that can also carry structured data.

    It *is* a `str`, so smolagents and the agent's code treat it as ordinary text, but Python code (tests, the UI)
    can read `.data` and `.metadata`:

        result = search_arxiv(query="conformal prediction")
        print(result)          # the text the agent sees
        result.data            # list of dicts with the parsed papers
    """

    data: Any
    metadata: dict

    def __new__(cls, text: str, data: Any = None, metadata: dict | None = None):
        obj = super().__new__(cls, text)
        obj.data = data
        obj.metadata = metadata or {}
        return obj


@dataclass
class Observation:
    tool_name: str
    category: str
    success: bool
    arguments: dict
    data: str
    sources: list[str]
    timestamp: str
    execution_time: float
    error: str | None = None
    step: int | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Event:
    """Something that happened during a run, for the UI's monitor and architecture view and for the logs."""

    type: str  # run_started, tools_selected, step, tool_called, tool_finished, verification, final_answer, error, ...
    payload: dict
    timestamp: float = field(default_factory=time.time)


class RunContext:
    """Everything that belongs to one request."""

    def __init__(self, task: str = "", run_id: str | None = None):
        self.allow_internet: bool | None = None  # set by AgentSession; None = no restriction known
        self.files: list[str] = []  # files the user uploaded in this conversation
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.task = task
        self.earlier_requests = ""  # what the user wrote before in this conversation
        self.observations: list[Observation] = []
        self.sources: dict[str, Source] = {}  # id -> Source
        self._by_url: dict[str, str] = {}  # normalized url -> id
        self.events: list[Event] = []
        self.listeners: list[Callable[[Event], None]] = []
        self.agent = None  # the running smolagents agent, used by load_tool
        self.step = 0
        self.code_steps: list = []  # the agent's steps with their code and output, for numbers it calculated
        self.claim_verdicts: dict = {}  # core/claims.py: what the model said about claims, so it is asked only once
        self.stop_requested = threading.Event()
        self.deadline: float | None = None  # time.time() at which the time budget ends; None = no budget
        self._lock = threading.RLock()

    # ---- time ----------------------------------------------------------------------------------------------
    def remaining(self) -> float:
        """Seconds left of the time budget."""
        return float("inf") if self.deadline is None else self.deadline - time.time()

    def is_over(self) -> bool:
        """Stop was pressed or the time budget is used up: start nothing new."""
        return self.stop_requested.is_set() or self.remaining() <= 0

    def wait(self, seconds: float) -> bool:
        """Wait before another try. False = do not try again: Stop was pressed, or the wait does not fit the time budget (then
        it returns at once). Use this instead of time.sleep in everything that a tool calls."""
        return seconds < self.remaining() and not self.stop_requested.wait(seconds)

    # ---- sources -------------------------------------------------------------------------------------------
    @staticmethod
    def normalize(url: str) -> str:
        url = url.strip().rstrip("/")
        for prefix in ("https://", "http://"):
            if url.lower().startswith(prefix):
                url = url[len(prefix):]
        return url.lower().removeprefix("www.")

    def cite(self, url: str, title: str = "", kind: str = "snippet", provider: str = "", published: str | None = None,
             tool: str = "") -> str:
        """Register a source and return its id (S1, S2, ...). The same URL always gets the same id.

        If a source is seen again with a stronger kind (a snippet that was later read), it is upgraded."""
        if kind not in SOURCE_KINDS:
            raise ValueError(f"kind must be one of {SOURCE_KINDS}")
        key = self.normalize(url)
        with self._lock:
            if key in self._by_url:
                source = self.sources[self._by_url[key]]
                if kind != "snippet" and source.kind == "snippet":
                    source.kind = kind
                source.title = source.title or title
                source.published = source.published or published
                return source.id
            sid = f"S{len(self.sources) + 1}"
            self.sources[sid] = Source(sid, url, title, kind, provider, published, tool)
            self._by_url[key] = sid
            return sid

    def find_source(self, url: str) -> Source | None:
        sid = self._by_url.get(self.normalize(url))
        return self.sources.get(sid) if sid else None

    # ---- observations and events ---------------------------------------------------------------------------
    def record(self, observation: Observation) -> None:
        with self._lock:
            observation.step = observation.step if observation.step is not None else self.step
            self.observations.append(observation)

    def emit(self, type_: str, **payload) -> Event:
        event = Event(type_, payload)
        with self._lock:
            self.events.append(event)
            listeners = list(self.listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:  # a broken UI listener must never break the agent
                pass
        return event

    def subscribe(self, listener: Callable[[Event], None]) -> None:
        self.listeners.append(listener)

    def failed_tools(self) -> list[Observation]:
        return [o for o in self.observations if not o.success]

    def summary(self) -> dict:
        return {
            "run_id": self.run_id,
            "tool_calls": len(self.observations),
            "failed_calls": len(self.failed_tools()),
            "sources": len(self.sources),
            "verified_sources": sum(s.verified for s in self.sources.values()),
        }


_current: contextvars.ContextVar[RunContext | None] = contextvars.ContextVar("current_run", default=None)
_default = RunContext(task="(no active run)", run_id="default")


# smolagents may run the agent's code in a helper thread (to enforce its time limit), and a new thread does not see
# the ContextVar. The process-wide `_active` run covers that case. Runs in one process are serialized by
# core/execution_manager.py, so there is at most one active run at a time.
_active: RunContext | None = None


def current_run() -> RunContext:
    """The context of the request being answered, or a shared default one outside a run."""
    return _current.get() or _active or _default


def set_current_run(context: RunContext | None):
    """Make `context` the current run. Returns a token for `reset_current_run`."""
    global _active
    _active = context
    return _current.set(context)


def reset_current_run(token) -> None:
    global _active
    _active = None
    _current.reset(token)


def cite(url: str, title: str = "", kind: str = "snippet", provider: str = "", published: str | None = None,
         tool: str = "") -> str:
    """Shortcut for `current_run().cite(...)`, used by tools."""
    return current_run().cite(url, title, kind, provider, published, tool)
