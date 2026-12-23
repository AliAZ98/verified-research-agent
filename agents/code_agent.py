"""The CodeAgent used by this project: smolagents' CodeAgent plus a few additions.

1. `interrupt_if_requested`: a step callback that stops the run when the user presses Stop or the time budget ends.
2. Step events: after each step it reports the step number, the code it ran, the observations, timing, errors and
   token usage to the RunContext, which feeds the UI's execution monitor and the logs.
3. Context budget: older tool output is shortened in what is sent to the model when it would not fit its context
   window (Ollama silently drops the oldest messages, the task first). The stored memory is never changed.
4. Final answer at the step limit: written with the citation rules, checked like any other answer, never blank. A
   retry never replaces a better answer, and an answer that was cut off says so.
5. The last steps carry a "steps left" note, and an empty reply is an error the model can read.

Everything else (the reasoning loop, code parsing, the Python executor, final_answer) is unchanged smolagents, so
what you learn in the Hugging Face Agents Course applies here directly.
"""

from __future__ import annotations

import copy
import re
import time
from dataclasses import replace

from smolagents import ActionStep, CodeAgent, PlanningStep
from smolagents.memory import ToolCall
from smolagents.models import ChatMessage, MessageRole
from smolagents.monitoring import TokenUsage
from smolagents.utils import AgentParsingError

from agents.model_factory import context_length, runs_locally
from config.settings import get_settings
from core.logging_setup import log_event, redact
from core.observation import RunContext
from core.verification import rank_sources
from prompts import load_prompt
from tools._util import key_sentences

NO_ANSWER = "No answer could be written from the collected evidence."
STOPPED = "The run was stopped before an answer was ready."
SHORTENED = "\n...[output shortened]"
REPEATED = "[the same text is given elsewhere]"
CUT_NOTICE = "\n\n*This answer was cut off at the length limit and is incomplete.*"

_MISSING_TOOL = re.compile(r"Forbidden function evaluation: '(\w+)' is not among the explicitly allowed tools")
# "[S3] Title", also behind what the agent printed in front of it: "Trial page: [S3] Title"
_SOURCE_LINE = re.compile(r"^[^\[\n]{0,80}\[S\d+\].*$", re.M)
# How older steps are shortened until the request fits: search result lists first, pages that were read last.
_ROUNDS = (("lists", 2500), ("lists", 1200), ("pages", 5000), ("lists", 600), ("pages", 2500), ("pages", 1200),
           ("lists", 250), ("pages", 400))


def _parts(text: str) -> list[str]:
    """`text` split in front of every source line."""
    starts = [m.start() for m in _SOURCE_LINE.finditer(text)]
    return [text[a:b] for a, b in zip([0, *starts], [*starts, len(text)]) if text[a:b].strip()]


def shorten(text: str, cap: int) -> str:
    """At most about `cap` characters: the first line of every source, so that its id can still be cited, and an equal
    share of the rest for each, filled with its sentences that have numbers and results."""
    if len(text) <= cap:
        return text
    kept, room = [], cap // 2
    for part in _parts(text):
        first, _, body = part.strip().partition("\n")
        body = first[110:] + "\n" + body             # a page on one line, or a long title
        room -= len(first[:110]) + 1
        if room < 0:
            break
        kept.append((first[:110], body.strip()))
    room += cap - cap // 2
    bodies = {}
    for left, (i, (_, body)) in zip(range(len(kept), 0, -1), sorted(enumerate(kept), key=lambda k: len(k[1][1]))):
        share = room // left                         # what a short part does not need goes to the longer ones
        bodies[i] = key_sentences(body, share) if len(body) <= share or share >= 100 else ""
        room -= len(bodies[i]) + 1
    return "\n".join(f"{first}\n{bodies[i]}".rstrip() for i, (first, _) in enumerate(kept)) + SHORTENED


def _is_list(text: str) -> bool:
    """Search results: several sources with a short text each, no page among them."""
    parts = _parts(text)
    return len(parts) > 2 and max(map(len, parts)) < 1500


def _without_repeats(steps: list) -> list:
    """Copies of the steps in which a long paragraph (a page read again, a result found twice) appears only the last time."""
    seen, out = set(), []
    for step in reversed(steps):
        if isinstance(step, ActionStep) and step.observations:
            lines, new = step.observations.split("\n"), []
            for line in lines:
                key = line.strip()
                if len(key) >= 200 and key in seen:
                    line = REPEATED
                elif len(key) >= 200:
                    seen.add(key)
                if line != REPEATED or new[-1:] != [REPEATED]:
                    new.append(line)
            if len(new) != len(lines) or REPEATED in new:
                step = replace(step, observations="\n".join(new))
        out.append(step)
    return out[::-1]


def _start(text: str, cap: int) -> str:
    return text if len(text) <= cap else text[:cap] + SHORTENED


def _shortened_step(step: ActionStep, cap: int) -> ActionStep:
    """A shorter copy of a step. tool_calls only repeats the code that is already in model_output."""
    own = max(cap, 1500)  # the model's own words and an error message are short, except when a reply went wrong
    return replace(
        step, tool_calls=None,
        observations=shorten(step.observations, cap) if step.observations else step.observations,
        model_output=_start(step.model_output, own) if isinstance(step.model_output, str) else step.model_output,
        error=Exception(_start(str(step.error), own)) if step.error else None)


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(part.get("text") or "" for part in content)
    return content or ""


def _size(messages: list[ChatMessage]) -> int:
    return sum(len(_text(m.content)) for m in messages)


def _message(role: MessageRole, text: str) -> ChatMessage:
    return ChatMessage(role=role, content=[{"type": "text", "text": text}])


def _fill(template: str, **values: str) -> str:
    """Fill {name} places in one pass; unlike str.format, braces in the template's values or a task do no harm."""
    return re.sub(r"\{(\w+)\}", lambda m: values.get(m.group(1), m.group(0)), template)


def _finish_reason(reply: ChatMessage) -> str | None:
    try:
        return reply.raw.choices[0].finish_reason
    except (AttributeError, IndexError, TypeError):
        return None


class VerifiedCodeAgent(CodeAgent):
    """A CodeAgent that reports its steps to a RunContext and keeps its requests inside the context window."""

    def __init__(self, *args, run_context: RunContext | None = None, deadline: float | None = None,
                 wrap_up_steps: int = 0, **kwargs):
        self.run_context = run_context
        self.deadline = deadline
        self.wrap_up_steps = wrap_up_steps
        self._context: int | None = None  # tokens one request may use; None = unknown, nothing is shortened
        self._context_known = False
        self._chars_per_token = 3.0  # a careful start (3.3 to 4 on English tool output), lowered when measured lower
        callbacks = list(kwargs.pop("step_callbacks", None) or []) + [self._report_step]
        super().__init__(*args, step_callbacks=callbacks, **kwargs)
        self._shared_model = self.model  # other sessions may use it too, so its settings are never changed

    # ---- context budget ------------------------------------------------------------------------------------
    def _look_up_context(self) -> None:
        self._context, self._context_known = context_length(self.model), True
        configured = getattr(self._shared_model, "kwargs", {}).get("max_tokens")
        if self._context and configured and runs_locally(self._shared_model):  # a longer reply would not fit
            self.model = copy.copy(self._shared_model)
            self.model.kwargs = {**self._shared_model.kwargs, "max_tokens": min(configured, self._reserve())}

    def _reserve(self) -> int:
        """Tokens kept free for the reply."""
        return min(8192, self._context // 4)

    def _input_chars(self, extra: int = 0) -> int | None:
        """How many characters of messages fit, leaving room for the reply. None = unknown."""
        if not self._context_known:
            self._look_up_context()
        if self._context is None:
            return None
        return int((self._context - self._reserve()) * self._chars_per_token) - extra

    def _measure(self, step: ActionStep) -> None:
        """Learn from a finished step: Ollama reports its real context once the model is loaded, and some languages
        need more tokens per character."""
        if step.step_number == 1:
            self._look_up_context()
        messages, usage = step.model_input_messages, step.token_usage
        if not messages or not usage or not usage.input_tokens or any(
                part.get("type") != "text" for m in messages if isinstance(m.content, list) for part in m.content):
            return
        self._chars_per_token = min(self._chars_per_token, _size(messages) / usage.input_tokens)

    def _fitted(self, head: list[ChatMessage], limit: int | None) -> list[ChatMessage]:
        """`head` plus the memory as messages, in at most `limit` characters if possible. Shortens copies of the steps
        and drops the oldest ones last; the head and the task always stay."""
        steps = list(self.memory.steps)

        def messages() -> list[ChatMessage]:
            return head + [m for s in steps if s is not None for m in s.to_messages()]

        def fits() -> bool:
            return _size(messages()) <= limit

        actions = [i for i, s in enumerate(steps) if isinstance(s, ActionStep)]
        if limit is None or not actions or fits():
            return messages()
        steps = _without_repeats(steps)
        if fits():
            return messages()
        full = list(steps)

        def cut(i: int, cap: int) -> None:
            steps[i] = _shortened_step(full[i], cap)

        *older, newest = actions
        cut(newest, max(1500, limit // 3))
        lists = [i for i in older if _is_list(full[i].observations or "")]
        groups = {"lists": lists, "pages": [i for i in older if i not in lists]}
        for group, cap in _ROUNDS:
            for i in groups[group]:
                if fits():
                    return messages()
                cut(i, cap)
        for i in older:
            if fits():
                return messages()
            steps[i] = None
        if not fits():
            cut(newest, 400)
        return messages()

    def write_memory_to_messages(self, summary_mode: bool = False) -> list[ChatMessage]:
        if summary_mode:  # used by planning steps only
            return super().write_memory_to_messages(summary_mode=True)
        note = self._steps_left_note()
        messages = self._fitted(self.memory.system_prompt.to_messages(), self._input_chars(len(note)))
        return messages + [_message(MessageRole.USER, note)] if note else messages

    def _steps_left_note(self) -> str:
        left = self.max_steps - self.step_number + 1  # including the current step
        if self.step_number < 1 or not 1 <= left <= min(self.wrap_up_steps, self.max_steps - 1):
            return ""
        return (f"Steps left, including this one: {left}. Do not start new searches unless a key fact is missing. Call "
                "final_answer(...) now with what the evidence supports, with [S#] after each claim; say what was not "
                "found.")

    # ---- steps ---------------------------------------------------------------------------------------------
    def _step_stream(self, memory_step: ActionStep):
        if self.run_context is not None:
            self.run_context.code_steps.append(memory_step)
        for output in super()._step_stream(memory_step):
            # smolagents would run an empty reply as an empty program and call that a success
            if isinstance(output, ToolCall) and not str(output.arguments).strip():
                raise AgentParsingError("Your reply was empty or was cut off. Reply with a short thought and one code "
                                        "block.", self.logger)
            yield output

    # ---- final answer at the step limit --------------------------------------------------------------------
    def provide_final_answer(self, task: str) -> ChatMessage:
        """Write the answer from the collected evidence when no steps are left. A blank, cut off or rejected answer is
        tried again while there is time; the one that is complete and has the fewest problems is returned."""
        prompts = load_prompt("final_answer_prompt")
        sources = rank_sources(self.run_context, task)[:25] if self.run_context else []
        shown = task if len(task) <= 4000 else f"{task[:1000]}\n...[shortened; the full task is above]...\n{task[-3000:]}"
        ask = _message(MessageRole.USER, _fill(
            prompts["post"], task=shown,
            sources="\n".join(f"[{s.id}] {(s.title or s.url)[:100]}" for s in sources) or "(none)"))
        head = [_message(MessageRole.SYSTEM, prompts["pre"])]
        effort = (getattr(self.model, "agent_config", None) or {}).get("final_reasoning_effort")
        options = {"reasoning_effort": effort} if effort else {}

        # An answer that a normal step sent back only for doubts is better than no answer.
        best = next((s["fallback"] for s in self._check_states() if s.get("fallback")), "")
        best_rank = (False, 0)  # is it cut off, number of problems
        extra, error, used = [], None, TokenUsage(0, 0)
        for _ in range(1 + int(get_settings().agents.get("max_answer_rejections", 2))):
            if self._stop_requested():
                break
            messages = self._fitted(head, self._input_chars(_size([ask, *extra]))) + [ask, *extra]
            try:
                reply = self.model.generate(messages, **options)
            except Exception as e:
                error = e
                break
            if reply.token_usage:
                used = TokenUsage(used.input_tokens + reply.token_usage.input_tokens,
                                  used.output_tokens + reply.token_usage.output_tokens)
            text, is_cut = _text(reply.content).strip(), _finish_reason(reply) == "length"
            problems = self._final_problems(text, is_cut)
            hard = [p for s in self._check_states() if s.get("last_report") for p in s["last_report"].problems]
            rank = (is_cut, 99 if is_cut or self._is_code(text) else len(hard))
            if text and (not best or rank <= best_rank):
                best, best_rank = text, rank
            if not problems or (self.deadline and time.time() > self.deadline):
                break
            extra = [_message(MessageRole.ASSISTANT, text[:6000])] if text else []
            extra.append(_message(MessageRole.USER, _fill(prompts["rejection"],
                                                          problems="\n".join(f"- {p}" for p in problems))))
        if not best:
            best = STOPPED if self._stop_requested() else NO_ANSWER
            if error is not None:
                best += f" The model failed: {redact(f'{type(error).__name__}: {error}')}"
        elif best_rank[0]:
            best += CUT_NOTICE
        return ChatMessage(role=MessageRole.ASSISTANT, content=best, token_usage=used)

    def _check_states(self) -> list[dict]:
        return [getattr(check, "state", {}) for check in self.final_answer_checks or []]

    def _is_code(self, text: str) -> bool:
        return self.code_block_tags[0] in text and "final_answer(" in text

    def _stop_requested(self) -> bool:
        return self.run_context is not None and self.run_context.stop_requested.is_set()

    def _final_problems(self, text: str, is_cut: bool) -> list[str]:
        """Why this final answer cannot be accepted yet. Uses the same checks as final_answer(...) in a normal step."""
        if not text:
            return ["The answer is empty."]
        if is_cut:
            return ["The answer was cut off at the length limit. Write a shorter, complete answer."]
        if self._is_code(text):
            return ["The answer is code. Write only the answer itself, as plain text."]
        for check in self.final_answer_checks or []:
            try:
                if not check(text, self.memory, agent=self):
                    return ["The answer did not pass an automatic check."]
            except Exception as e:
                return getattr(check, "state", {}).get("sent") or [str(e)]
        return []

    # ---- reporting -----------------------------------------------------------------------------------------
    def _report_step(self, step, agent=None) -> None:
        if isinstance(step, ActionStep):
            self._measure(step)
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
            step.error.args = (step.error.message,)  # str(error), which the model reads, uses args
