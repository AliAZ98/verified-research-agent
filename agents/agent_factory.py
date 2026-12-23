"""Builds a ready-to-run agent from a profile, a model and a tool selection.

    from agents.agent_factory import build_agent
    agent = build_agent(tools=[...smolagents tools...], profile=settings.profile("research"))

Most of the time you do not call this directly: core/execution_manager.py selects tools, builds the agent with this
function and runs it.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable

from smolagents.models import ChatMessage, MessageRole

from config.settings import get_settings
from core.observation import RunContext
from core.verification import Verifier, claim_check_mode, make_final_answer_check
from prompts import load_prompt

from agents.code_agent import VerifiedCodeAgent
from agents.model_factory import create_model, runs_locally, with_limits

log = logging.getLogger("agent.verification")
ASK_SECONDS = 30  # the most time one question of the claim check may take


def make_ask(model, run_context: RunContext | None, deadline: float | None) -> Callable[[str], str] | None:
    """The claim check's question to the model (core/claims.py -> judge), or None for paid and unknown models."""
    cfg = getattr(model, "agent_config", None) or {}
    if not runs_locally(model) or cfg.get("provider") == "transformers":  # transformers has other argument names
        return None
    quick = with_limits(model, timeout=ASK_SECONDS, max_tokens=600, temperature=0)
    options = {"reasoning_effort": cfg["final_reasoning_effort"]} if cfg.get("final_reasoning_effort") else {}

    def ask(text: str) -> str:
        if run_context is not None and run_context.stop_requested.is_set():
            return ""
        if deadline is not None and deadline - time.time() < ASK_SECONDS:
            return ""
        messages = [ChatMessage(role=role, content=[{"type": "text", "text": t}]) for role, t in (
            (MessageRole.SYSTEM, load_prompt("verification_prompt")["judge"]), (MessageRole.USER, f"{text}\n\nVerdicts:"))]
        reply: queue.Queue = queue.Queue()

        def generate() -> None:
            try:
                reply.put(str(quick.generate(messages, **options).content or ""))
            except Exception as e:  # a check that fails must never break the answer
                log.warning("the claim check got no answer from the model: %s", type(e).__name__)
                reply.put("")

        threading.Thread(target=generate, daemon=True).start()
        while True:  # Stop does not wait for the reply; the request itself ends after ASK_SECONDS at the latest
            try:
                return reply.get(timeout=0.2)
            except queue.Empty:
                if run_context is not None and run_context.stop_requested.is_set():
                    return ""
    return ask


def build_agent(tools: list, profile: dict, model=None, model_name: str | None = None, max_steps: int | None = None,
                temperature: float | None = None, run_context: RunContext | None = None,
                time_budget: float | None = None, verify: bool = True) -> VerifiedCodeAgent:
    settings = get_settings()
    cfg = settings.agents
    if model is None:
        overrides = {"temperature": temperature} if temperature is not None else None
        model = create_model(model_name, overrides)
    instructions = load_prompt(profile.get("prompt", "system_prompt"))["instructions"]
    budget = time_budget or cfg.get("time_budget_seconds")
    deadline = time.time() + budget if budget else None
    if run_context is not None:
        run_context.deadline = deadline  # waits inside tools end with it (core/http.py)
    checks = []
    if verify:
        mode = claim_check_mode(cfg.get("claim_check"))
        verifier = Verifier(run_context, strict_citations=bool(profile.get("require_citations")), claim_check=mode,
                            ask=make_ask(model, run_context, deadline) if mode != "off" else None)
        checks.append(make_final_answer_check(verifier))
    executor = cfg.get("executor", {})
    return VerifiedCodeAgent(
        tools=tools,
        model=model,
        instructions=instructions,
        max_steps=max_steps or settings.max_steps,
        planning_interval=cfg.get("planning_interval"),
        verbosity_level=cfg.get("verbosity_level", 1),
        additional_authorized_imports=executor.get("additional_authorized_imports", []),
        executor_type=executor.get("type", "local"),
        executor_kwargs={"timeout_seconds": executor.get("timeout_seconds", 300)}
        if executor.get("type", "local") == "local" else {},
        final_answer_checks=checks,
        run_context=run_context,
        deadline=deadline,
        wrap_up_steps=int(cfg.get("wrap_up_steps") or 0),
        name=None,
        description=None,
    )
