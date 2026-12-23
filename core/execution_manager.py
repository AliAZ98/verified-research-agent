"""Runs one request end to end. This file is the architecture diagram in code:

    User Request
      -> Tool Selection        (ToolSelector picks 3-10 tools for this request and profile)
      -> Smolagents CodeAgent  (VerifiedCodeAgent writes and runs code that calls the tools)
      -> Tool categories       (internet / research / local / applications, plus MCP tools)
      -> Observation & Verification (every call is recorded; the final answer is checked; failed checks go back
                               to the agent for another step, within the max_steps and time budgets)
      -> Final Answer          (annotated with sources and verification notes)

`AgentSession` keeps what lives longer than one request: the registry, the MCP connections, the conversation and the
persistent memory. `run()` is a generator of `Event`s, so the CLI and the UI can show progress live; the last event is
`run_finished` with the final answer and the verification report.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator

from smolagents.utils import AgentError, AgentGenerationError

from config.settings import get_settings
from core.logging_setup import log_event, redact
from core.memory import ConversationMemory, MemoryStore
from core.observation import Event, RunContext, reset_current_run, set_current_run
from core.tool_registry import ToolRegistry
from core.tool_selector import ToolSelector, find_tools, load_tool, set_active_registry
from core.verification import Verifier

log = logging.getLogger("agent.run")
_run_lock = threading.Lock()  # one agent run at a time per process (tools share the current RunContext)


@dataclass
class RunOptions:
    profile: str | None = None
    model: str | None = None
    temperature: float | None = None
    max_steps: int | None = None
    selection_mode: str | None = None
    max_tools: int | None = None
    categories: list[str] | None = None  # None = the profile's categories
    manual_tools: list[str] | None = None
    allow_internet: bool = True
    mcp_servers: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)  # uploaded files, already copied into the workspace
    verify: bool = True


class AgentSession:
    def __init__(self, registry: ToolRegistry | None = None, mcp_manager=None, model=None):
        self.settings = get_settings()
        self.registry = registry or ToolRegistry.default()
        set_active_registry(self.registry)
        self.mcp = mcp_manager
        self.model = model  # an already-built model (tests use a fake one); otherwise built per request
        self.conversation = ConversationMemory()
        self.store = MemoryStore()
        self.session_id = self.store.new_session()
        self.current: RunContext | None = None
        self.agent = None
        self.files: list[str] = []  # uploaded in this conversation; in public mode the only user files it may read

    # ---- control -------------------------------------------------------------------------------------------
    def stop(self) -> None:
        """Ask the running agent to stop after its current step."""
        if self.current is not None:
            self.current.stop_requested.set()
        if self.agent is not None:
            self.agent.interrupt()

    def reset(self) -> None:
        self.conversation.clear()
        self.files.clear()
        self.session_id = self.store.new_session()

    # ---- running -------------------------------------------------------------------------------------------
    def select_tools(self, task: str, options: RunOptions, model=None):
        profile = self.settings.profile(options.profile)
        categories = options.categories if options.categories is not None else profile.get("categories") or None
        if not options.allow_internet:
            categories = [c for c in (categories or ["internet", "research", "local", "applications"])
                          if c in ("local",)]
        selector = ToolSelector(self.registry, model=model)
        selection = selector.select(task, profile, mode=options.selection_mode, max_tools=options.max_tools,
                                    categories=categories, manual=options.manual_tools)
        if not options.allow_internet:
            selection.tools = [t for t in selection.tools if not t.requires_network]
        return profile, selection

    def run(self, task: str, options: RunOptions | None = None) -> Iterator[Event]:
        """Run a request and yield events as they happen. The last event is 'run_finished'."""
        options = options or RunOptions()
        events: queue.Queue = queue.Queue()
        context = RunContext(task=task)
        context.allow_internet = options.allow_internet
        self.files += [f for f in options.files if f not in self.files]
        context.files = list(self.files)
        context.subscribe(events.put)
        self.current = context
        worker = threading.Thread(target=self._run_worker, args=(task, options, context), daemon=True)
        worker.start()
        while True:
            try:
                event = events.get(timeout=0.2)
            except queue.Empty:
                if not worker.is_alive() and events.empty():
                    break
                continue
            yield event
            if event.type == "run_finished":
                break
        worker.join(timeout=5)

    def run_sync(self, task: str, options: RunOptions | None = None) -> dict:
        """Run a request and return the final payload (answer, report, observations)."""
        final = {}
        for event in self.run(task, options):
            if event.type == "run_finished":
                final = event.payload
        return final

    def _run_worker(self, task: str, options: RunOptions, context: RunContext) -> None:
        with _run_lock:
            token = set_current_run(context)
            started = time.time()
            answer, report, error = "", None, None
            try:
                answer, report = self._execute(task, options, context)
            except Exception as e:  # model unreachable, missing key, ... : report instead of crashing the UI
                if context.stop_requested.is_set():
                    from agents.code_agent import STOPPED

                    answer = STOPPED
                else:
                    log.exception("run failed")
                    error = f"{type(e).__name__}: {redact(str(e))}"
                    answer = f"The agent could not finish: {error}"
                    context.emit("error", message=error)
            finally:
                self.agent = None
                reset_current_run(token)
            seconds = round(time.time() - started, 2)
            self.conversation.add("user", task)
            self.conversation.add("assistant", answer)
            self.store.add_message(self.session_id, "user", task, context.run_id)
            self.store.add_message(self.session_id, "assistant", answer, context.run_id,
                                   meta={"report": report.to_dict() if report else None, "seconds": seconds})
            for obs in context.observations:
                self.store.add_tool_execution(self.session_id, context.run_id, obs)
            log_event("run_finished", run=context.run_id, seconds=seconds, error=error, **context.summary())
            context.emit("run_finished", answer=answer, report=report.to_dict() if report else None,
                         seconds=seconds, error=error, summary=context.summary(),
                         observations=[o.to_dict() for o in context.observations],
                         sources=[s.to_dict() for s in context.sources.values()])

    def _execute(self, task: str, options: RunOptions, context: RunContext):
        from agents.agent_factory import build_agent
        from agents.code_agent import NO_ANSWER, STOPPED
        from agents.model_factory import create_model, with_limits

        model = self.model or create_model(options.model, {"temperature": options.temperature}
                                           if options.temperature is not None else None)
        model_name = options.model or self.settings.models.get("default")
        context.emit("run_started", task=redact(task), profile=options.profile or self.settings.agents.get(
            "default_profile"), model=model_name)
        log_event("request", run=context.run_id, task=task[:500], model=model_name, profile=options.profile)

        if options.mcp_servers and self.mcp is not None:
            for name in options.mcp_servers:
                if not self.mcp.is_connected(name):
                    try:
                        self.mcp.connect(name, self.registry)
                        context.emit("mcp_connected", server=name)
                    except Exception as e:
                        context.emit("error", message=f"MCP server {name}: {type(e).__name__}: {e}")

        profile, selection = self.select_tools(task, options, model=model)
        tools = [spec.tool for spec in selection.tools]
        if self.settings.tools.get("selection", {}).get("allow_discovery", True) and selection.mode != "manual":
            tools += [find_tools, load_tool]
        context.emit("tools_selected", mode=selection.mode, note=selection.note,
                     tools=[{"name": t.name, "category": t.category, "reason": selection.reasons.get(t.name, "")}
                            for t in selection.tools])
        log_event("tools_selected", run=context.run_id, mode=selection.mode, tools=selection.names)

        request = task
        if options.files:
            request += "\n\nFiles provided by the user (paths you can pass to tools):\n" + "\n".join(
                f"- {f}" for f in options.files)
        request = self.conversation.as_context(request)
        context.earlier_requests = "\n".join(t.text for t in self.conversation.turns if t.role == "user")

        agent = build_agent(tools=tools, profile=profile, model=model, max_steps=options.max_steps,
                            run_context=context, verify=options.verify)
        context.agent = agent
        self.agent = agent
        try:
            output = agent.run(request)
        except AgentError as e:
            out_of_time = agent.deadline is not None and time.time() > agent.deadline
            model_failed = isinstance(e, AgentGenerationError)
            has_evidence = any(o.success for o in context.observations)
            if context.stop_requested.is_set() or not (has_evidence if model_failed else out_of_time):
                raise
            if model_failed:  # often one request that took too long: ask once more, without the client's own retries
                agent.model = with_limits(agent.model)
            output = agent.provide_final_answer(request).content  # use the evidence collected so far
            if model_failed and str(output).startswith(NO_ANSWER):
                raise
        answer = "" if output is None else str(output)
        if not answer.strip():
            answer = STOPPED if agent.interrupt_switch else NO_ANSWER

        verifier = Verifier(context, strict_citations=bool(profile.get("require_citations")),
                            claim_check=get_settings().agents.get("claim_check"))
        report = verifier.check(answer, task)
        final = verifier.annotate(answer, report) if options.verify else answer
        usage = agent.monitor.get_total_token_counts() if hasattr(agent, "monitor") else None
        context.emit("final_answer", answer=final, ok=report.ok,
                     input_tokens=getattr(usage, "input_tokens", None), output_tokens=getattr(usage, "output_tokens", None))
        return final, report
