"""Requests must fit the model's context window: shortening (agents/code_agent.py) and the window's size
(agents/model_factory.py)."""

import copy

import pytest
import requests
from smolagents import ActionStep, CodeAgent, TaskStep
from smolagents.memory import ToolCall
from smolagents.models import ChatMessage, MessageRole
from smolagents.monitoring import Timing, TokenUsage

from agents.code_agent import VerifiedCodeAgent, _size, _text, shorten
from agents.model_factory import context_length
from fakes import FakeResponse, ScriptedModel

TASK = "Compare the two methods in {braces}."


def make_agent(sizes, context=16384, **kwargs):
    agent = VerifiedCodeAgent(tools=[], model=ScriptedModel([]), verbosity_level=0, **kwargs)
    agent.model.agent_config = {"provider": "vllm", "context_length": context}
    agent.memory.steps = [TaskStep(task=TASK)]
    for i, size in enumerate(sizes, 1):
        text = "".join(f"\n[S{i * 10 + n}] Title {n} of step {i}\n" + f"word{i}{n} " * (size // 30) for n in range(5))[:size]
        agent.memory.steps.append(ActionStep(
            step_number=i, timing=Timing(0, 1), model_output=f"Thought: {i}\n<code>\nprint({i})\n</code>",
            tool_calls=[ToolCall("python_interpreter", f"print({i})", "c")], observations="Execution logs:" + text))
    return agent


@pytest.mark.parametrize("sizes", [[12_000] * 12, [60_000], [300] * 40, [12_000, 60_000], [300] * 400])
def test_long_memory_fits_and_keeps_the_task(sizes):
    agent = make_agent(sizes)
    before = copy.deepcopy(agent.memory.get_full_steps())
    messages = agent.write_memory_to_messages()
    assert _size(messages) <= agent._input_chars()
    assert messages[0].role == MessageRole.SYSTEM and _text(messages[0].content) == agent.memory.system_prompt.system_prompt
    assert sum(TASK in _text(m.content) for m in messages) == 1
    assert f"Thought: {len(sizes)}\n" in "".join(_text(m.content) for m in messages)  # the newest step is still there
    assert agent.memory.get_full_steps() == before


def test_source_ids_of_shortened_steps_can_still_be_cited():
    agent = make_agent([12_000] * 5)
    text = "".join(_text(m.content) for m in agent.write_memory_to_messages())
    assert "[output shortened]" in text
    assert all(f"[S{i * 10 + n}]" in text for i in range(1, 6) for n in range(5))


def test_shorten_never_cuts_an_id():
    text = "".join(f"[S{n}] A title of some length\nbody text\n" for n in range(10, 99))
    listed = [line for line in shorten(text, 400).splitlines() if line.startswith("[S")]
    assert listed and all(line.endswith("A title of some length") for line in listed)


RESULT = "Efficacy after 12 months was 75% at seasonal sites and 68% at standard sites."
PAGE = "Trial page: [S7] A malaria trial\n" + "The background of this trial is described here at length. " * 60 + RESULT


def test_the_results_at_the_end_of_a_page_survive():
    short = shorten(PAGE, 700)
    assert len(short) < 760 and short.startswith("Trial page: [S7]") and RESULT in short
    both = shorten("[S1] Short note\nOnly this.\n" + PAGE, 900)  # a short part leaves its room to the long one
    assert "Only this." in both and RESULT in both


def test_tables_and_lines_keep_their_form():
    rows = "".join(f"| net{i} | 0.{800 + i} |\n" for i in range(60))
    short = shorten("Execution logs:\nThe scores follow.\n| Model | Dice |\n|---|---|\n" + rows, 600)
    assert len(short) < 640 and "| Model | Dice |\n" in short            # the header explains the numbers
    kept = [line for line in short.splitlines() if line.startswith("| net")]
    assert len(kept) > 10 and all(line + "\n" in rows for line in kept) and kept == sorted(kept)
    code = shorten("Execution logs:\ndef f(x):\n" + "".join(f"    y{i} = {i}\n" for i in range(100)), 600)
    assert "\n    y99 = 99" in code
    line = shorten("[S1] Title\n" + "word " * 400 + "It cost 75 euros " + "word " * 400 + "\nshort line 1", 700)
    assert "75 euros" in line                                             # a long line without full stops is not lost


def test_code_and_errors_keep_their_beginning():
    from agents.code_agent import _shortened_step
    step = ActionStep(step_number=1, timing=Timing(0, 1), model_output="a = 1\n" * 1000, error=ValueError("first " + "x" * 9000))
    short = _shortened_step(step, 400)
    assert short.model_output.startswith("a = 1\na = 1\n") and str(short.error).startswith("first")


def test_a_page_that_was_read_again_is_sent_once():
    agent = make_agent([12_000] * 5)
    for step in agent.memory.steps[2:5]:
        step.observations += "\n" + PAGE
    text = "".join(_text(m.content) for m in agent.write_memory_to_messages())
    assert text.count(RESULT) == 1 and "[the same text is given elsewhere]" in text


def test_a_page_among_search_results_is_not_a_list():
    from agents.code_agent import _is_list
    results = "".join(f"[S{n}] Title {n}\nA short snippet.\n" for n in range(1, 6))
    assert _is_list(results) and not _is_list(results + PAGE)


@pytest.mark.parametrize("context,sizes", [(None, [12_000] * 12), (16384, [300] * 3)])
def test_messages_are_unchanged_without_a_limit_or_when_they_fit(context, sizes):
    agent = make_agent(sizes, context)
    assert agent.write_memory_to_messages() == CodeAgent.write_memory_to_messages(agent)


def test_a_task_larger_than_the_window_is_still_sent():
    agent = make_agent([5000] * 3)
    agent.memory.steps[0] = TaskStep(task="x" * 100_000)
    assert any("x" * 100_000 in _text(m.content) for m in agent.write_memory_to_messages())


def test_a_long_error_or_reply_is_shortened_too():
    agent = make_agent([300])
    step = agent.memory.steps[1]
    step.model_output, step.error = "y" * 40_000, ValueError("z" * 40_000)
    assert _size(agent.write_memory_to_messages()) <= agent._input_chars()
    assert len(step.model_output) == 40_000 and len(str(step.error)) == 40_000


def test_characters_per_token_are_only_lowered():
    agent = make_agent([300])
    step = agent.memory.steps[1]
    step.model_input_messages = [ChatMessage(MessageRole.USER, [{"type": "text", "text": "a" * 1000}])]
    for tokens, expected in ((200, 3.0), (500, 2.0), (250, 2.0)):
        step.token_usage = TokenUsage(tokens, 1)
        agent._measure(step)
        assert agent._chars_per_token == expected


# ---- the size of the window ------------------------------------------------------------------------------------
class Configured:
    agent_config = {"provider": "ollama", "model_id": "m", "api_base": "http://127.0.0.1:11434/v1",
                    "context_length": 16384}


@pytest.mark.parametrize("answer,expected", [
    ({"models": [{"name": "m:latest", "context_length": 32768}]}, 32768), ({"models": []}, 16384),
    ({"models": [{"name": "m:latest"}]}, 16384), ({"models": [{"name": "other", "context_length": 4096}]}, 16384),
    (requests.ConnectionError(), 16384)])
def test_ollama_reports_the_real_context(monkeypatch, answer, expected):
    def get(url, timeout):
        assert url == "http://127.0.0.1:11434/api/ps"
        if isinstance(answer, Exception):
            raise answer
        return FakeResponse(200, answer)

    monkeypatch.setattr(requests, "get", get)
    assert context_length(Configured()) == expected


def test_unknown_context_is_none():
    assert context_length(ScriptedModel([])) is None


# ---- settings of the model for one run ---------------------------------------------------------------------------
class Settings(ScriptedModel):
    def __init__(self, provider="ollama", max_tokens=8192, **cfg):
        super().__init__([])
        self.kwargs = {"max_tokens": max_tokens, "temperature": 0.2}
        self.agent_config = {"provider": provider, "model_id": "m", "context_length": 16384, **cfg}


def limited(model, monkeypatch, context=16384):
    monkeypatch.setattr("agents.code_agent.context_length", lambda model: context)
    agent = VerifiedCodeAgent(tools=[], model=model, verbosity_level=0)
    agent._look_up_context()
    return agent


def test_a_reply_may_not_be_longer_than_the_room_kept_for_it(monkeypatch):
    model = Settings()
    agent = limited(model, monkeypatch)
    assert agent.model.kwargs == {"max_tokens": 4096, "temperature": 0.2}
    assert model.kwargs["max_tokens"] == 8192  # other sessions may use this model
    monkeypatch.setattr("agents.code_agent.context_length", lambda model: 65536)
    agent._look_up_context()
    assert agent.model.kwargs["max_tokens"] == 8192
    assert limited(Settings(max_tokens=2000), monkeypatch).model.kwargs["max_tokens"] == 2000


@pytest.mark.parametrize("model", [Settings("openai"), Settings("openai_compatible", api_base="https://api.paid.example/v1"),
                                   ScriptedModel([])])
def test_cloud_and_unknown_models_keep_their_settings(model, monkeypatch):
    assert limited(model, monkeypatch).model is model


@pytest.mark.parametrize("provider,cfg,local", [
    ("ollama", {}, True), ("ollama", {"api_base": "http://192.168.1.5:11434/v1"}, True), ("vllm", {}, True),
    ("ollama", {"model_id": "big:480b-cloud"}, False), ("ollama", {"api_base": "https://ollama.com/v1"}, False),
    ("openai_compatible", {"api_base": "http://gpu-box:8000/v1"}, True), ("gemini", {}, False),
    ("openai_compatible", {"api_base": "https://openrouter.ai/api/v1"}, False), ("transformers", {}, False)])
def test_only_local_models_are_asked_about_claims(provider, cfg, local):
    from agents.agent_factory import make_ask

    model = Settings(provider, **cfg)
    ask = make_ask(model, None, None)
    assert (ask is not None) is local
    if ask:
        ask("Claim 1: x")
        assert "Claim 1: x" in str(model.calls[-1]) and model.kwargs["max_tokens"] == 8192


def test_the_claim_question_respects_stop_time_and_errors(monkeypatch):
    import time

    from agents.agent_factory import make_ask
    from core.observation import RunContext

    model, run = Settings(), RunContext()
    assert make_ask(model, run, time.time() + 10)("x") == "" and not model.calls
    assert make_ask(model, run, time.time() + 100)("x") and len(model.calls) == 1
    run.stop_requested.set()
    assert make_ask(model, run, None)("x") == "" and len(model.calls) == 1
    monkeypatch.setattr(Settings, "generate", lambda *a, **k: 1 / 0)
    assert make_ask(model, None, None)("x") == ""


def test_stop_does_not_wait_for_the_claim_question(monkeypatch):
    import threading
    import time

    from agents.agent_factory import make_ask
    from core.observation import RunContext

    released, run = threading.Event(), RunContext()
    monkeypatch.setattr(Settings, "generate", lambda *a, **k: released.wait(20))
    threading.Timer(0.3, run.stop_requested.set).start()
    start = time.time()
    assert make_ask(Settings(), run, None)("x") == "" and time.time() - start < 3
    released.set()


def test_a_question_uses_the_clients_limits_only_in_the_copy():
    from agents.model_factory import create_model, with_limits

    model = create_model()
    quick = with_limits(model, timeout=30, max_tokens=600)
    assert (quick.client.max_retries, quick.client.timeout, quick.kwargs["max_tokens"]) == (0, 30, 600)
    assert model.client.max_retries > 0 and model.client.timeout == 180 and model.kwargs["max_tokens"] == 8192
