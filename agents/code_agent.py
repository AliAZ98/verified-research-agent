"""The CodeAgent used by this project: smolagents' CodeAgent plus two small additions.

1. `interrupt_if_requested`: a step callback that stops the run when the user presses Stop or the time budget ends.
2. Step events: after each step it reports the step number, the code it ran, the observations, timing, errors and
   token usage to the RunContext, which feeds the UI's execution monitor and the logs.

Everything else (the reasoning loop, code parsing, the Python executor, final_answer) is unchanged smolagents, so
what you learn in the Hugging Face Agents Course applies here directly.
"""

from __future__ import annotations

import re
import time

from smolagents import ActionStep, CodeAgent, PlanningStep

from core.logging_setup import log_event, redact
from core.observation import RunContext


_MISSING_TOOL = re.compile(r"Forbidden function evaluation: '(\w+)' is not among the explicitly allowed tools")


class VerifiedCodeAgent(CodeAgent):
    """A CodeAgent that reports its steps to a RunContext."""

    def __init__(self, *args, run_context: RunContext | None = None, deadline: float | None = None, **kwargs):
        self.run_context = run_context
        self.deadline = deadline
        callbacks = list(kwargs.pop("step_callbacks", None) or []) + [self._report_step]
        super().__init__(*args, step_callbacks=callbacks, **kwargs)

    def _report_step(self, step, agent=None) -> None:
        run = self.run_context
        if run is None:
            return
        if isinstance(step, ActionStep):
            usage = step.token_usage
            duration = round((step.timing.end_time or time.time()) - step.timing.start_time, 2)
            payload = {
                "step": step.step_number,
                "code": redact(step.code_action or "")[:4000],
                "observations": redact(step.observations or "")[:3000],
                "error": redact(str(step.error)) if step.error else None,
                "seconds": duration,
                "input_tokens": usage.input_tokens if usage else None,
                "output_tokens": usage.output_tokens if usage else None,
                "final": step.is_final_answer,
            }
            run.step = step.step_number + 1
            run.emit("step", **payload)
            self._load_missing_tool(step)
            log_event("agent_step", run=run.run_id, **{k: v for k, v in payload.items() if k != "code"})
        elif isinstance(step, PlanningStep):
            run.emit("plan", plan=redact(str(step.plan))[:3000])
        if run.stop_requested.is_set() or (self.deadline and time.time() > self.deadline):
            if self.deadline and time.time() > self.deadline:
                run.emit("error", message="Time budget reached; stopping.")
            self.interrupt()

    def _load_missing_tool(self, step) -> None:
        """If the model called a registry tool it was not given, add it (when the policy allows) and say so in the
        error it will read, instead of leaving it to guess. Same effect as the model calling load_tool itself."""
        match = _MISSING_TOOL.search(str(step.error or ""))
        if not match:
            return
        from core.tool_selector import add_tool_to_agent

        result = add_tool_to_agent(match.group(1))
        note = (f"\nNote: {result} Call it again in your next step." if result.startswith("Loaded")
                else f"\nNote: {result}")
        if hasattr(step.error, "message"):
            step.error.message += note
