"""Whole runs through AgentSession -> ToolSelector -> CodeAgent -> tools -> verification, with a scripted model
instead of an LLM, so every step is repeatable. Live runs with Ollama are in test_live.py (marked `llm`)."""

import pytest

import core.http as http
import tools.internet.search as search
from core.exceptions import ProviderUnavailableError
from core.execution_manager import AgentSession, RunOptions
from core.permissions import confirmations
from fakes import ScriptedModel, code
from test_tools_mocked import ARXIV_FEED, fake_get_json

WEATHER_ROUTES = {
    "https://geocoding-api.open-meteo.com": {"results": [
        {"name": "Istanbul", "country": "Türkiye", "latitude": 41.0, "longitude": 28.9}]},
    "https://api.open-meteo.com": {"timezone": "Europe/Istanbul", "current": {
        "time": "2026-12-18T12:00", "temperature_2m": 9.3, "apparent_temperature": 7.0, "relative_humidity_2m": 60,
        "precipitation": 0.0, "weather_code": 0, "wind_speed_10m": 5.0, "wind_direction_10m": 180},
        "current_units": {"temperature_2m": "°C", "apparent_temperature": "°C", "relative_humidity_2m": "%",
                          "precipitation": "mm", "wind_speed_10m": "km/h"}},
}


@pytest.fixture()
def session_factory(registry, settings, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "cache_dir", tmp_path)  # keep the memory database out of the real cache
    monkeypatch.setitem(settings.agents, "verbosity_level", 0)

    def make(replies):
        return AgentSession(registry=registry, model=ScriptedModel(replies))
    return make


def run(session, task, **options):
    events = list(session.run(task, RunOptions(**options)))
    return events, events[-1].payload


def test_weather_question_end_to_end(session_factory, monkeypatch):
    monkeypatch.setattr(http, "get_json", fake_get_json(WEATHER_ROUTES))
    session = session_factory([
        code('print(get_current_weather(city="Istanbul"))', "I need the current weather."),
        code('final_answer("It is 9.3°C and clear in Istanbul [S1].")', "I have it."),
    ])
    events, final = run(session, "What is the current weather in Istanbul?", profile="general")
    types = [e.type for e in events]
    for expected in ("run_started", "tools_selected", "tool_called", "tool_finished", "step", "verification",
                     "final_answer", "run_finished"):
        assert expected in types, expected
    assert "9.3°C" in final["answer"] and "**Sources**" in final["answer"] and "open-meteo" in final["answer"]
    assert final["report"]["problems"] == [] and final["summary"]["tool_calls"] == 1
    assert final["error"] is None
    history = session.store.history(session.session_id)
    assert [m["role"] for m in history][-2:] == ["user", "assistant"]


def test_answer_from_memory_is_sent_back_for_current_information(session_factory, monkeypatch):
    monkeypatch.setattr(http, "get_json", fake_get_json(WEATHER_ROUTES))
    session = session_factory([
        code('final_answer("It is sunny in Istanbul.")', "I think I know."),
        code('print(get_current_weather(city="Istanbul"))', "Verification asked me to use a tool."),
        code('final_answer("It is 9.3°C and clear [S1].")', "Now with a source."),
    ])
    events, final = run(session, "What is the weather in Istanbul today?", profile="general")
    checks = [e.payload["ok"] for e in events if e.type == "verification"]
    assert checks == [False, True]
    assert "9.3" in final["answer"]


def test_graceful_recovery_when_search_is_down(session_factory, monkeypatch):
    """Example task 12: every search provider fails; the agent says so instead of inventing results."""
    for name in ("_ddgs", "_searxng", "_tavily", "_firecrawl"):
        monkeypatch.setattr(search, name, lambda *a, _n=name, **k: (_ for _ in ()).throw(
            ProviderUnavailableError(f"{_n} unavailable")))
    session = session_factory([
        code('r = web_search(query="latest NVIDIA GPU news")\nprint(r)', "Search the news."),
        code('final_answer("I could not retrieve current news: every search provider is unavailable right now.")',
             "The tool failed; report it honestly."),
    ])
    events, final = run(session, "Find the latest news about NVIDIA GPUs", profile="internet")
    finished = [e.payload for e in events if e.type == "tool_finished"]
    assert finished and not finished[0]["success"]
    assert "could not retrieve" in final["answer"]
    assert "Tools that failed" in final["answer"] and final["summary"]["failed_calls"] == 1


def test_research_report_with_references(session_factory, monkeypatch, settings):
    """Example task 11 (multi-tool research report), with arXiv mocked."""
    monkeypatch.setattr(http, "get_text", lambda url, **kw: ARXIV_FEED)
    session = session_factory([
        code('print(search_arxiv(query="conformal prediction segmentation", max_results=3))', "Find papers."),
        code('print(generate_markdown_report(title="CP for segmentation", '
             'body_markdown="One relevant paper [S1] [paper].", filename="pytest_e2e_report"))', "Write the report."),
        code('final_answer("Report written. Key paper: Conformal Prediction for Medical Image Segmentation [S1].")',
             "Done."),
    ])
    events, final = run(session, "Find papers on conformal prediction for segmentation and write a Markdown report",
                        profile="research")
    assert final["report"]["problems"] == []
    report = next(settings.outputs_dir.rglob("pytest_e2e_report*.md"))
    assert "arxiv.org/abs/2401.01234" in report.read_text(encoding="utf-8")
    report.unlink()


def test_external_write_waits_for_approval(session_factory, settings, monkeypatch):
    monkeypatch.setitem(settings.permissions, "applications", {"read_only": False})
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.test/hook")
    sent = []
    monkeypatch.setattr(http, "post_json", lambda *a, **k: sent.append(a) or {})
    session = session_factory([
        code('print(discord_send_message(text="Training finished"))', "Send it."),
        code('final_answer("The message is waiting for your approval.")', "It needs approval."),
    ])
    events, final = run(session, "Tell the team on Discord that training finished", profile="custom",
                        manual_tools=["discord_send_message"], selection_mode="manual")
    assert sent == [] and len(confirmations.list_pending()) == 1
    assert "approval" in final["answer"].lower()


def test_stop_interrupts_the_run(session_factory):
    session = session_factory([code(f'print({i})', "keep going") for i in range(20)])
    seen = []
    for event in session.run("count forever", RunOptions(profile="custom", max_steps=20)):
        seen.append(event.type)
        if event.type == "step":
            session.stop()
    assert seen[-1] == "run_finished" and seen.count("step") < 5


def test_model_failure_is_reported_not_raised(registry, settings, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "cache_dir", tmp_path)

    class Broken(ScriptedModel):
        def generate(self, *a, **k):
            raise ConnectionError("model server is down")

    session = AgentSession(registry=registry, model=Broken([]))
    final = session.run_sync("hello", RunOptions(profile="custom"))
    assert "could not finish" in final["answer"] or final["error"] or "down" in final["answer"]


def test_tool_the_agent_was_not_given_is_loaded_on_demand(session_factory):
    session = session_factory([
        code('print(example_word_stats(text="a b a"))', "Use a tool I was not given."),
        code('print(example_word_stats(text="a b a"))', "It was loaded; call it again."),
        code('final_answer("done")', "Done."),
    ])
    events, final = run(session, "count words", profile="custom", manual_tools=["calculate"], selection_mode="manual")
    assert "tool_loaded" in [e.type for e in events]
    assert [o["tool_name"] for o in final["observations"]] == ["example_word_stats"]


def test_no_internet_runs_cannot_load_online_tools(session_factory):
    session = session_factory([
        code('print(load_tool(name="get_current_weather"))', "Load the weather tool."),
        code('final_answer("could not")', "Done."),
    ])
    events, final = run(session, "calculate 2+2 and weather", profile="general", allow_internet=False)
    step = next(e.payload for e in events if e.type == "step")
    assert "switched off" in step["observations"]


# ---- the last steps, the step limit and the time budget ----------------------------------------------------------
SEARCH = code('print(search_arxiv(query="conformal prediction segmentation", max_results=3))', "Find papers.")
CITED = "One paper studies conformal prediction for segmentation [S1]."


@pytest.fixture()
def research(session_factory, monkeypatch):
    """Run a research request with arXiv mocked and one step, so that the final answer is written at the limit."""
    monkeypatch.setattr(http, "get_text", lambda url, **kw: ARXIV_FEED)

    def go(replies, task="Find papers on conformal prediction", **options):
        session = session_factory(replies)
        events, final = run(session, task, **{"profile": "research", "max_steps": 1, **options})
        return session, events, final
    return go


def checks(events):
    return [e.payload["ok"] for e in events if e.type == "verification"]


def test_uncited_answer_at_the_step_limit_is_sent_back(research):
    session, events, final = research([SEARCH, "There is one paper.", CITED])
    assert checks(events) == [False, True]
    assert final["answer"].startswith(CITED) and final["report"]["problems"] == []
    last = session.model.calls[-1]
    assert "There is one paper." in str(last) and "cites none" in str(last)


@pytest.mark.parametrize("replies,expected", [
    (["", CITED], CITED),
    ([None, CITED], CITED),
    (["", " ", ""], "No answer could be written"),
    (["There is one paper.", "", ""], "There is one paper."),
    (['<code>\nfinal_answer("x")\n</code>', CITED], CITED)])
def test_the_answer_at_the_step_limit_is_never_blank(research, replies, expected):
    _, _, final = research([SEARCH, *replies])
    assert final["answer"].startswith(expected) and final["error"] is None


def test_a_cut_retry_does_not_replace_a_complete_answer(research, monkeypatch):
    import agents.code_agent as code_agent

    monkeypatch.setattr(code_agent, "_finish_reason", lambda reply: "length" if "cut" in reply.content else "stop")
    assert research([SEARCH, "Complete but uncited.", "cut", "cut"])[2]["answer"].startswith("Complete but uncited.")
    assert research([SEARCH, "cut of", CITED])[2]["answer"].startswith(CITED)


def fail_from_call(monkeypatch, number):
    real = ScriptedModel.generate

    def generate(self, *args, **kwargs):
        if len(self.calls) + 1 >= number:
            raise ConnectionError("model server is down")
        return real(self, *args, **kwargs)
    monkeypatch.setattr(ScriptedModel, "generate", generate)


def test_a_model_error_at_the_step_limit_is_reported(research, monkeypatch):
    fail_from_call(monkeypatch, 2)
    _, _, final = research([SEARCH])
    assert "No answer could be written" in final["answer"] and "model server is down" in final["answer"]


def test_a_model_error_in_a_retry_keeps_the_first_answer(research, monkeypatch):
    fail_from_call(monkeypatch, 3)
    assert research([SEARCH, "There is one paper."])[2]["answer"].startswith("There is one paper.")


def test_braces_in_the_task_are_kept(research):
    session, _, final = research([SEARCH, CITED], task="Papers about {x}, {sources} and {task}")
    assert "Papers about {x}, {sources} and {task}" in str(session.model.calls[-1][-1].content)
    assert final["answer"].startswith(CITED)


def test_reasoning_effort_is_only_sent_when_configured(research, monkeypatch):
    sent = []
    real = ScriptedModel.generate
    monkeypatch.setattr(ScriptedModel, "generate", lambda self, *a, **k: sent.append(k.get("reasoning_effort"))
                        or real(self, *a, **k))
    research([SEARCH, CITED])
    monkeypatch.setattr(ScriptedModel, "agent_config", {"final_reasoning_effort": "none"}, raising=False)
    research([SEARCH, CITED])
    assert sent == [None, None, None, "none"]


def test_stop_before_the_final_answer_makes_no_model_call(session_factory):
    session = session_factory([code("print(1)"), "An answer nobody wants."])
    for event in session.run("count", RunOptions(profile="custom", max_steps=1)):
        if event.type == "tools_selected":
            session.current.stop_requested.set()
    assert "stopped" in event.payload["answer"] and len(session.model.calls) == 1


def test_running_out_of_time_still_gives_one_attempt_at_an_answer(research, settings, monkeypatch):
    monkeypatch.setitem(settings.agents, "time_budget_seconds", 0.001)
    session, _, final = research([SEARCH, "There is one paper.", CITED], max_steps=5)
    assert final["error"] is None and final["answer"].startswith("There is one paper.")
    assert len(session.model.calls) == 2


def test_only_the_last_steps_say_how_many_are_left(session_factory, settings, monkeypatch):
    def notes():
        session = session_factory([code(f"print({i})") for i in range(5)] + ["The end."])
        run(session, "count", profile="custom", max_steps=5)
        return ["Steps left" in str(messages[-1].content) for messages in session.model.calls]

    assert notes() == [False, False, True, True, True, False]  # the last call writes the final answer
    monkeypatch.setitem(settings.agents, "wrap_up_steps", 0)
    assert not any(notes())


def test_an_empty_reply_is_an_error_and_the_run_goes_on(session_factory):
    session = session_factory(["", code('final_answer("done")')])
    events, final = run(session, "say done", profile="custom")
    steps = [e.payload for e in events if e.type == "step"]
    assert "empty or was cut off" in steps[0]["error"] and steps[1]["error"] is None
    assert final["answer"].startswith("done") and "empty or was cut off" in str(session.model.calls[1])


def test_the_model_reads_that_a_missing_tool_was_loaded(session_factory):
    session = session_factory([code('print(example_word_stats(text="a"))'), code('final_answer("done")')])
    run(session, "count words", profile="custom", manual_tools=["calculate"], selection_mode="manual")
    assert "Call it again in your next step" in str(session.model.calls[1])


def test_an_empty_final_answer_is_sent_back(session_factory):
    session = session_factory([code('final_answer("")'), code('final_answer("done")')])
    events, final = run(session, "say done", profile="custom")
    assert checks(events) == [False, True] and final["answer"].startswith("done")
    session = session_factory([code('final_answer("")')] * 3)
    assert run(session, "say done", profile="custom")[1]["answer"].startswith("No answer could be written")


# ---- claims, cut answers, failures ------------------------------------------------------------------------------
INVENTED = "The paper on conformal prediction reports 589 images [S1]."


@pytest.fixture()
def send_back(settings, monkeypatch):
    monkeypatch.setitem(settings.agents, "claim_check", "send_back")


def test_the_claim_check_is_off_in_the_whole_run(research, settings, monkeypatch):
    monkeypatch.setitem(settings.agents, "claim_check", False)       # what YAML makes of a bare off
    _, events, final = research([SEARCH, INVENTED])
    assert checks(events) == [True] and "Worth checking" not in final["answer"] and "589:" not in final["answer"]


def test_by_default_a_doubtful_claim_costs_no_rewrite(research):
    session, events, final = research([SEARCH, INVENTED, "never asked for"])
    assert checks(events) == [True] and len(session.model.calls) == 2
    assert final["answer"].startswith(INVENTED) and "Worth checking" in final["answer"] and "589" in final["report"]["claim_notes"][0]


@pytest.mark.usefixtures("send_back")
def test_an_invented_number_is_sent_back_and_corrected(research):
    session, events, final = research([SEARCH, INVENTED, CITED])
    assert checks(events) == [False, True] and final["answer"].startswith(CITED)
    assert "No tool result contains 589" in str(session.model.calls[-1])


@pytest.mark.usefixtures("send_back")
def test_a_claim_that_stays_unsupported_is_marked(research):
    _, _, final = research([SEARCH, INVENTED, INVENTED, INVENTED])
    assert f"{INVENTED} *(589: not in any source)*" in final["answer"]
    assert final["report"]["unsupported"] == {INVENTED: "589: not in any source"}


@pytest.mark.usefixtures("send_back")
def test_a_doubt_leads_to_one_rewrite_at_the_step_limit(research):
    doubtful = f"{CITED} It used 589 images."
    session, events, final = research([SEARCH, doubtful, doubtful, "never asked for"])
    assert [e.payload["sent_back"] for e in events if e.type == "verification"] == [True, False]
    assert final["answer"].startswith(doubtful) and len(session.model.calls) == 3  # a scripted model gets no question
    assert "No tool result contains 589" in final["answer"]


@pytest.mark.usefixtures("send_back")
def test_a_retry_with_a_problem_does_not_replace_an_answer_with_a_doubt(research):
    doubtful = f"{CITED} It used 589 images."
    assert research([SEARCH, doubtful, INVENTED, INVENTED])[2]["answer"].startswith(doubtful)


@pytest.mark.usefixtures("send_back")
def test_an_answer_with_a_doubt_survives_a_model_failure(research, monkeypatch):
    fail_from_call(monkeypatch, 3)
    doubtful = f"{CITED} It used 589 images."
    _, _, final = research([SEARCH, code(f"final_answer({doubtful!r})")], max_steps=4)
    assert final["error"] is None and final["answer"].startswith(doubtful)


@pytest.mark.usefixtures("send_back")
def test_a_calculated_number_is_accepted_end_to_end(session_factory, monkeypatch):
    monkeypatch.setattr(http, "get_json", fake_get_json(WEATHER_ROUTES))
    answer = "It is 9.3°C, which is 82.15% of the way [S1]."
    for source, ok in (("print(9.3 * 60 / 6.79225)", True), ("print(82.15)", False)):
        session = session_factory([code('print(get_current_weather(city="Istanbul"))'), code(source),
                                   code(f"final_answer({answer!r})")] * 3)
        events, _ = run(session, "What is the weather in Istanbul? Divide by 6.79225.", profile="general", max_steps=4)
        assert checks(events)[0] is ok


def test_a_cut_answer_says_so(research, monkeypatch):
    import agents.code_agent as code_agent

    monkeypatch.setattr(code_agent, "_finish_reason", lambda reply: "length" if "cut" in reply.content else "stop")
    answer = research([SEARCH, "cut one", "cut two", "cut three"])[2]["answer"]
    assert answer.startswith("cut three") and "was cut off at the length limit" in answer
    assert "was cut off" not in research([SEARCH, "cut one", CITED])[2]["answer"]


def fail_once(monkeypatch, number):
    real, count = ScriptedModel.generate, []

    def generate(self, *args, **kwargs):
        count.append(1)
        if len(count) == number:
            raise TimeoutError("request timed out")
        return real(self, *args, **kwargs)
    monkeypatch.setattr(ScriptedModel, "generate", generate)


def test_one_model_timeout_does_not_lose_the_evidence(research, monkeypatch):
    fail_once(monkeypatch, 2)
    _, _, final = research([SEARCH, CITED], max_steps=5)
    assert final["answer"].startswith(CITED) and final["error"] is None


def test_a_model_that_stays_away_is_reported_as_an_error(research, monkeypatch):
    fail_from_call(monkeypatch, 2)
    _, events, final = research([SEARCH], max_steps=5)
    assert "AgentGenerationError" in final["error"] and "could not finish" in final["answer"]


def test_a_stopped_run_says_so_without_an_error(session_factory):
    session = session_factory([code(f"print({i})") for i in range(20)])
    events = []
    for event in session.run("count forever", RunOptions(profile="custom", max_steps=20)):
        events.append(event)
        if event.type == "step":
            session.stop()
    assert events[-1].payload["answer"].startswith("The run was stopped") and events[-1].payload["error"] is None
    assert "error" not in [e.type for e in events]


def test_stop_and_the_time_limit_of_a_run_end_with_it(session_factory, monkeypatch, settings):
    from core.observation import current_run

    monkeypatch.setattr(http, "get_json", fake_get_json(WEATHER_ROUTES))
    monkeypatch.setitem(settings.agents, "time_budget_seconds", 60)
    asks, final = code('print(get_current_weather(city="Istanbul"))'), code('final_answer("It is 9.3°C [S1].")')
    first, other = session_factory([asks, final, asks, final]), session_factory([asks, final])
    for event in first.run("What is the weather in Istanbul?", RunOptions(profile="general")):
        if event.type == "tool_finished":
            first.current.deadline = 1.0                     # long over
            first.stop()
    stopped = first.current
    assert stopped.is_over() and not current_run().is_over()
    first.model.replies = [asks, final]
    for session in (first, other):                           # the same session again, and another one
        payload = run(session, "What is the weather in Istanbul?", profile="general")[1]
        assert "9.3°C" in payload["answer"] and session.current is not stopped and not session.current.failed_tools()
        assert session.current.remaining() > 0


def test_the_other_calls_of_a_step_are_not_made_after_stop(session_factory, monkeypatch):
    def get_json(*args, **kwargs):
        session.stop()                                       # pressed while the first call runs
        return fake_get_json(WEATHER_ROUTES)(*args, **kwargs)

    monkeypatch.setattr(http, "get_json", get_json)
    session = session_factory([code('for _ in range(3):\n    print(get_current_weather(city="Istanbul"))')])
    run(session, "What is the weather in Istanbul?", profile="general")
    assert [o.success for o in session.current.observations] == [True, False, False]
