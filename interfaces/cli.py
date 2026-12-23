"""Command-line interface. Run `python main.py --help` for every option."""

from __future__ import annotations

import argparse
import json
import sys
import textwrap

from config.settings import get_settings


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python main.py",
        description="Modular smolagents CodeAgent environment (internet, research, local and application tools).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            examples:
              python main.py                                  interactive chat, default profile and model
              python main.py --profile research -q "Find 5 recent papers on conformal prediction for segmentation"
              python main.py --list-tools --category research
              python main.py --test-tool get_current_weather --args '{"city": "Istanbul"}'
              python main.py --doctor
            """))
    p.add_argument("-q", "--query", help="run one request and exit (otherwise an interactive session starts)")
    p.add_argument("--profile", help="agent profile from config/agents.yaml")
    p.add_argument("--model", help="model name from config/models.yaml")
    p.add_argument("--temperature", type=float)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--selection-mode", choices=["keyword", "category", "semantic", "llm", "manual", "all"])
    p.add_argument("--max-tools", type=int)
    p.add_argument("--tools", help="comma-separated tool names to use (manual selection)")
    p.add_argument("--no-internet", action="store_true", help="only local tools")
    p.add_argument("--mcp", help="comma-separated MCP servers to connect for this session")
    p.add_argument("--no-verify", action="store_true", help="skip answer verification")
    p.add_argument("--list-tools", action="store_true")
    p.add_argument("--category", help="with --list-tools: only this category")
    p.add_argument("--list-providers", action="store_true", help="models and API providers")
    p.add_argument("--list-mcp", action="store_true", help="configured MCP servers and their status")
    p.add_argument("--list-profiles", action="store_true")
    p.add_argument("--test-tool", metavar="NAME", help="run one tool directly")
    p.add_argument("--args", default="", help="JSON arguments for --test-tool (default: the tool's example)")
    p.add_argument("--select", metavar="TASK", help="show which tools would be selected for TASK, then exit")
    p.add_argument("--doctor", action="store_true", help="check the environment")
    p.add_argument("--google-login", action="store_true", help="one-time Google OAuth consent for app tools")
    p.add_argument("--json", action="store_true", help="machine-readable output for list commands")
    return p


EXAMPLE_ARGS = {
    "kb_add_documents": {"path_or_url": "workspace/demo", "collection": "demo"},
    "kb_search": {"query": "How are CT images normalized?", "collection": "demo", "top_k": 3},
    "kb_list_collections": {},
    "web_search": {"query": "smolagents CodeAgent documentation", "max_results": 5},
    "search_news": {"query": "NVIDIA GPU", "max_results": 5},
    "get_current_weather": {"city": "Istanbul"},
    "get_weather_forecast": {"city": "Istanbul", "days": 3},
    "get_exchange_rate": {"base": "USD", "targets": "EUR,TRY"},
    "search_arxiv": {"query": "conformal prediction segmentation", "max_results": 3},
    "search_wikipedia": {"query": "conformal prediction", "max_results": 1},
    "calculate": {"expression": "16 * 1024**3 / 2 / 1e9"},
    "get_current_datetime": {"timezone": "Europe/Istanbul"},
    "inspect_gpu": {},
    "inspect_pytorch_environment": {},
    "search_github_repositories": {"query": "nnU-Net", "max_results": 3},
    "search_huggingface_models": {"task": "image-segmentation", "max_results": 5},
}


def _print_tools(registry, category: str | None, as_json: bool) -> None:
    specs = [s for s in registry.all() if not category or s.category == category]
    if as_json:
        print(json.dumps([{k: v for k, v in s.to_dict().items() if k != "inputs"} for s in specs], indent=2))
        return
    current = None
    for s in specs:
        if s.category != current:
            current = s.category
            print(f"\n== {current.upper()} ==")
        ok, why = s.availability()
        state = "ready" if ok and s.enabled else ("disabled" if not s.enabled else "unavailable: " + "; ".join(why))
        key = " [key]" if s.requires_api_key else ""
        print(f"  {s.name:<32} {s.risk_level:<6} {state}{key}\n      {s.description[:110]}")
    print(f"\n{len(specs)} tools; {sum(1 for s in specs if s.enabled and s.available)} ready.")


def _confirm_in_terminal(action) -> bool:
    print(f"\n*** The agent wants to run this:\n{action.details}\n")
    answer = input("*** Allow this action? Type 'yes' to approve: ").strip().lower()
    return answer == "yes"


def _show_event(event) -> None:
    p = event.payload
    t = event.type
    if t == "tools_selected":
        print(f"[tools: {p['mode']}] " + ", ".join(x["name"] for x in p["tools"]) + (f"  ({p['note']})" if p.get("note") else ""))
    elif t == "tool_called":
        args = ", ".join(f"{k}={str(v)[:50]!r}" for k, v in p["arguments"].items())
        print(f"  -> {p['tool']}({args})")
    elif t == "tool_finished":
        print(f"  <- {p['tool']} {'ok' if p['success'] else 'FAILED'} in {p['seconds']}s"
              + (f": {p['error'][:150]}" if p.get("error") else ""))
    elif t == "step":
        tokens = f", tokens in/out {p['input_tokens']}/{p['output_tokens']}" if p.get("input_tokens") else ""
        print(f"[step {p['step']} done in {p['seconds']}s{tokens}]" + (f" error: {p['error'][:200]}" if p.get("error") else ""))
    elif t == "verification":
        if p.get("sent_back", not p["ok"]):
            print("[verification sent the answer back: " + "; ".join(p["problems"] + p.get("doubts", []))[:300] + "]")
    elif t == "tool_loaded":
        print(f"[agent loaded tool {p['tool']}]")
    elif t == "error":
        print(f"[error] {p['message']}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252; tools return Unicode
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    from core.logging_setup import setup_logging

    setup_logging()
    settings = get_settings()

    if args.google_login:
        from tools.applications._google import login

        print(login())
        return 0

    from core.tool_registry import ToolRegistry

    registry = ToolRegistry.default()

    if args.doctor:
        from interfaces.doctor import run_doctor

        return run_doctor(registry)
    if args.list_profiles:
        for name, prof in settings.agents.get("profiles", {}).items():
            print(f"{name:<16} {prof.get('description', '')}\n{'':<16} always: {', '.join(prof.get('always', []))}")
        return 0
    if args.list_providers:
        from agents.model_factory import PROVIDERS, list_models
        from interfaces.doctor import PROVIDER_KEYS
        import os

        print("Model providers:")
        for k, v in PROVIDERS.items():
            print(f"  {k:<18} {v}")
        print("\nConfigured models:")
        for m in list_models():
            print(f"  {'*' if m['default'] else ' '} {m['name']:<26} {m['provider']:<17} "
                  f"{'ready' if m['ready'] else 'not ready'}: {m['status']}")
        print("\nAPI keys (optional):")
        for label, env in PROVIDER_KEYS.items():
            print(f"  {'set    ' if os.environ.get(env) else 'not set'} {env:<22} {label}")
        return 0

    from mcp_integration.manager import MCPManager

    mcp = MCPManager()
    if args.list_mcp:
        rows = mcp.status()
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for s in rows:
                print(f"{s['name']:<17} {s['transport']:<16} {s['trust']:<10} {s['status']}\n{'':<17} {s['description']}")
        return 0
    servers = [s.strip() for s in (args.mcp or "").split(",") if s.strip()]
    for name in servers:
        try:
            names = mcp.connect(name, registry)  # only servers enabled in mcp_servers.yaml can start
            print(f"[mcp] {name}: {', '.join(names)}")
        except Exception as e:
            print(f"[mcp] {name} not connected: {e}")
    if args.list_tools:  # after MCP, so `--mcp time --list-tools` shows the server's tools too
        _print_tools(registry, args.category, args.json)
        return 0

    if args.test_tool:
        if args.test_tool not in registry:
            print(f"No tool named '{args.test_tool}'. Use --list-tools.")
            return 2
        spec = registry.get(args.test_tool)
        kwargs = json.loads(args.args) if args.args else EXAMPLE_ARGS.get(args.test_tool)
        if kwargs is None:
            print(f"{spec.name} needs arguments: {json.dumps(spec.inputs, indent=2)}\nPass them with --args '{{...}}'")
            return 2
        ok, why = spec.availability()
        if not ok:
            print(f"Note: {spec.name} is unavailable: {'; '.join(why)}")
        from core.permissions import confirmations

        confirmations.interactive_callback = _confirm_in_terminal
        print(spec.tool(**kwargs))
        return 0

    from core.execution_manager import AgentSession, RunOptions

    session = AgentSession(registry=registry, mcp_manager=mcp)
    options = RunOptions(profile=args.profile, model=args.model, temperature=args.temperature,
                         max_steps=args.max_steps, selection_mode=args.selection_mode, max_tools=args.max_tools,
                         manual_tools=[t.strip() for t in args.tools.split(",")] if args.tools else None,
                         allow_internet=not args.no_internet, verify=not args.no_verify)
    if args.tools:
        options.selection_mode = "manual"
    if args.select:
        _, selection = session.select_tools(args.select, options)
        print(f"mode={selection.mode}")
        for t in selection.tools:
            print(f"  {t.name:<32} {selection.reasons.get(t.name, '')}")
        return 0

    from core.permissions import confirmations

    confirmations.interactive_callback = _confirm_in_terminal
    profile = settings.profile(args.profile)
    print(f"Profile: {profile['name']} | model: {args.model or settings.models.get('default')} | "
          f"{len(registry)} tools in the catalog")

    def ask(question: str) -> None:
        final = {}
        for event in session.run(question, options):
            _show_event(event)
            if event.type == "run_finished":
                final = event.payload
        print("\n" + "=" * 80 + "\n" + final.get("answer", "") + "\n" + "=" * 80)
        summary = final.get("summary", {})
        print(f"({final.get('seconds')}s, {summary.get('tool_calls', 0)} tool calls, "
              f"{summary.get('failed_calls', 0)} failed, {summary.get('verified_sources', 0)}/"
              f"{summary.get('sources', 0)} sources verified)")

    try:
        if args.query:
            ask(args.query)
            return 0
        print("Type a request. Commands: /reset (new conversation), /exit")
        while True:
            try:
                question = input("\nyou> ").strip()
            except EOFError:
                break
            if question in ("/exit", "/quit", "exit", "quit"):
                break
            if question == "/reset":
                session.reset()
                print("Conversation cleared.")
                continue
            if question:
                try:
                    ask(question)
                except KeyboardInterrupt:
                    session.stop()
                    print("\nStopped.")
    finally:
        mcp.shutdown()
    return 0
