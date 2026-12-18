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
