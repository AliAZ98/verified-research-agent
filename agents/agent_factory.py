"""Builds a ready-to-run agent from a profile, a model and a tool selection.

    from agents.agent_factory import build_agent
    agent = build_agent(tools=[...smolagents tools...], profile=settings.profile("research"))

Most of the time you do not call this directly: core/execution_manager.py selects tools, builds the agent with this
function and runs it.
"""

from __future__ import annotations

import time

from config.settings import get_settings
from core.observation import RunContext
from core.verification import Verifier, make_final_answer_check
from prompts import load_prompt

from agents.code_agent import VerifiedCodeAgent
from agents.model_factory import create_model


def build_agent(tools: list, profile: dict, model=None, model_name: str | None = None, max_steps: int | None = None,
                temperature: float | None = None, run_context: RunContext | None = None,
                time_budget: float | None = None, verify: bool = True) -> VerifiedCodeAgent:
    settings = get_settings()
    cfg = settings.agents
    if model is None:
        overrides = {"temperature": temperature} if temperature is not None else None
        model = create_model(model_name, overrides)
    instructions = load_prompt(profile.get("prompt", "system_prompt"))["instructions"]
    checks = []
    if verify:
        verifier = Verifier(run_context, strict_citations=bool(profile.get("require_citations")))
        checks.append(make_final_answer_check(verifier))
    executor = cfg.get("executor", {})
    budget = time_budget or cfg.get("time_budget_seconds")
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
        deadline=time.time() + budget if budget else None,
        name=None,
        description=None,
    )
