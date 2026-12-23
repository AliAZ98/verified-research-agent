"""Gradio web UI: chat, settings sidebar, tool explorer, execution monitor, MCP servers and a live architecture view.

Run with `python app.py` (http://127.0.0.1:7871 by default; --port changes it).

Everything the monitor and the architecture view show comes from the real `Event`s that the run emits (see
core/execution_manager.py); nothing is animated for show. In public mode (on a Hugging Face Space, or with
AGENT_PUBLIC_MODE=true) Python execution, application tools, MCP connections, the knowledge base and everything that
writes are refused, here and in core/permissions.py, whatever the UI sends.
"""

from __future__ import annotations

import html
import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path

import gradio as gr

from config.settings import get_settings
from core.logging_setup import redact, setup_logging
from core.observation import RunContext, reset_current_run, set_current_run
from core.permissions import confirmations
from core.tool_registry import CATEGORIES, ToolRegistry

# ---------------------------------------------------------------------------------------------------------------
# Look: charcoal background, navy components, light-blue text.
CHARCOAL, CHARCOAL_2, NAVY, NAVY_2, LIGHT_BLUE, ACCENT = "#1f2124", "#2a2d31", "#13233f", "#1b3157", "#b9dcff", "#5aa9ff"

CSS = f"""
:root, .dark {{ color-scheme: dark; }}
.gradio-container {{ background: {CHARCOAL} !important; max-width: 100% !important; }}
#arch svg {{ width: 100%; height: auto; }}
.event-table table {{ font-size: 12px; }}
footer {{ display: none !important; }}
"""


def make_theme():
    pairs = {
        "body_background_fill": CHARCOAL, "body_text_color": LIGHT_BLUE, "body_text_color_subdued": "#8fb3d9",
        "background_fill_primary": CHARCOAL_2, "background_fill_secondary": NAVY,
        "block_background_fill": NAVY, "block_border_color": NAVY_2, "block_label_background_fill": NAVY_2,
        "block_label_text_color": LIGHT_BLUE, "block_title_text_color": LIGHT_BLUE,
        "input_background_fill": CHARCOAL_2, "input_border_color": NAVY_2,
        "border_color_primary": NAVY_2, "panel_background_fill": NAVY,
        "button_primary_background_fill": ACCENT, "button_primary_text_color": "#0b1526",
        "button_secondary_background_fill": NAVY_2, "button_secondary_text_color": LIGHT_BLUE,
        "color_accent": ACCENT, "color_accent_soft": NAVY_2, "link_text_color": ACCENT,
        "table_even_background_fill": CHARCOAL_2, "table_odd_background_fill": NAVY,
        "checkbox_background_color": CHARCOAL_2, "slider_color": ACCENT,
    }
    import inspect

    accepted = set(inspect.signature(gr.themes.Base.set).parameters)
    settings = {k: v for k, v in pairs.items() if k in accepted}
    settings.update({k + "_dark": v for k, v in pairs.items() if k + "_dark" in accepted})
    return gr.themes.Base(primary_hue="blue", neutral_hue="slate").set(**settings)


# ---------------------------------------------------------------------------------------------------------------
# Architecture view, highlighted from events.
NODES = {  # id: (label, x, y, w)
    "request": ("User Request", 20, 40, 150),
    "selection": ("Dynamic Tool Selection", 220, 40, 200),
    "agent": ("Smolagents CodeAgent", 470, 40, 200),
    "final": ("Final Answer", 720, 40, 150),
    "internet": ("Internet Tools", 60, 190, 170),
    "research": ("Research Tools", 250, 190, 170),
    "local": ("Local Tools", 440, 190, 170),
    "applications": ("Application Tools", 630, 190, 170),
    "mcp": ("MCP Manager", 160, 300, 170),
    "registry": ("Tool Registry", 360, 300, 170),
    "verification": ("Observation & Verification", 560, 300, 230),
}
EDGES = [("request", "selection"), ("selection", "agent"), ("agent", "final"), ("agent", "internet"),
         ("agent", "research"), ("agent", "local"), ("agent", "applications"), ("internet", "verification"),
         ("research", "verification"), ("local", "verification"), ("applications", "verification"),
         ("verification", "agent"), ("registry", "selection"), ("mcp", "registry")]


def event_nodes(event_type: str, payload: dict) -> list[str]:
    """Which boxes an event lights up."""
    if event_type == "run_started":
        return ["request"]
    if event_type == "tools_selected":
        return ["registry", "selection"]
    if event_type in ("step", "plan", "tool_loaded"):
        return ["agent"]
    if event_type in ("tool_called", "tool_finished"):
        nodes = [payload.get("category")] if payload.get("category") in CATEGORIES else []
        if "__" in str(payload.get("tool", "")):
            nodes.append("mcp")
        if event_type == "tool_finished":
            nodes.append("verification")
        return nodes
    if event_type == "mcp_connected":
        return ["mcp", "registry"]
    if event_type == "verification":
        return ["verification"]
    if event_type in ("final_answer", "run_finished"):
        return ["final"]
    return []


def architecture_svg(active: list[str] | None = None, visited: set[str] | None = None, error: bool = False) -> str:
    active, visited = set(active or []), set(visited or [])

    def box(node_id):
        label, x, y, w = NODES[node_id]
        return x, y, w, 44

    parts = [f'<svg viewBox="0 0 900 370" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif">',
             '<defs><marker id="ah" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
             f'<path d="M0,0 L8,4 L0,8 z" fill="#6c87a8"/></marker></defs>']
    for a, b in EDGES:
        ax, ay, aw, ah = box(a)
        bx, by, bw, bh = box(b)
        x1, y1 = ax + aw / 2, ay + ah / 2
        x2, y2 = bx + bw / 2, by + bh / 2
        if ay == by:  # same row: side to side
            x1, x2 = (ax + aw, bx) if ax < bx else (ax, bx + bw)
        elif ay < by:
            y1, y2 = ay + ah, by
        else:
            y1, y2 = ay, by + bh
        hot = a in active or b in active
        parts.append(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" '
                     f'stroke="{ACCENT if hot else "#3d5677"}" stroke-width="{2.5 if hot else 1.3}" '
                     f'marker-end="url(#ah)"/>')
    for node_id, (label, x, y, w) in NODES.items():
        if node_id in active:
            fill, stroke, color = ("#5a1f24", "#ff7b7b", "#ffd6d6") if error else (ACCENT, "#d9ecff", "#0b1526")
        elif node_id in visited:
            fill, stroke, color = NAVY_2, ACCENT, LIGHT_BLUE
        else:
            fill, stroke, color = NAVY, "#34496a", "#8fb3d9"
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="44" rx="9" fill="{fill}" stroke="{stroke}" '
                     f'stroke-width="1.5"/>')
        parts.append(f'<text x="{x + w / 2}" y="{y + 27}" text-anchor="middle" font-size="13" fill="{color}">'
                     f'{html.escape(label)}</text>')
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------------------------------------------
# Shared state: one registry and MCP manager per process, one AgentSession per browser session.
_registry: ToolRegistry | None = None
_mcp = None
_sessions: dict[str, object] = {}
_init_lock = threading.Lock()


def registry() -> ToolRegistry:
    global _registry, _mcp
    with _init_lock:
        if _registry is None:
            from mcp_integration.manager import MCPManager

            _registry = ToolRegistry.default()
            _mcp = MCPManager()
    return _registry


def mcp_manager():
    registry()
    return _mcp


def session_for(request: gr.Request | None):
    from core.execution_manager import AgentSession

    key = getattr(request, "session_hash", None) or "local"
    with _init_lock:
        if key not in _sessions:
            _sessions[key] = None
    if _sessions[key] is None:
        _sessions[key] = AgentSession(registry=registry(), mcp_manager=mcp_manager())
    return _sessions[key]


def default_model() -> str:
    settings = get_settings()
    if os.environ.get("AGENT_MODEL"):
        return os.environ["AGENT_MODEL"]
    if settings.on_hf_space:
        return "hf-qwen2.5-coder-32b"  # the model the original Space template used; needs HF_TOKEN as a Space secret
    return settings.models.get("default")


# ---------------------------------------------------------------------------------------------------------------
# Chat.
def _event_row(event) -> list:
    p = event.payload
    t = time.strftime("%H:%M:%S", time.localtime(event.timestamp))
    detail = ""
    if event.type == "run_started":
        detail = f"model={p.get('model')} profile={p.get('profile')}"
    elif event.type == "tools_selected":
        detail = f"{p.get('mode')}: " + ", ".join(x["name"] for x in p.get("tools", []))
    elif event.type == "tool_called":
        detail = f"{p.get('tool')}({json.dumps(p.get('arguments', {}), ensure_ascii=False)[:160]})"
    elif event.type == "tool_finished":
        status = "ok" if p.get("success") else f"FAILED: {p.get('error')}"
        detail = f"{p.get('tool')} {status} in {p.get('seconds')}s; sources {', '.join(p.get('sources') or []) or '-'}"
    elif event.type == "step":
        detail = (f"step {p.get('step')} {p.get('seconds')}s tokens in/out {p.get('input_tokens')}/"
                  f"{p.get('output_tokens')}" + (f" ERROR {p.get('error')[:120]}" if p.get("error") else ""))
    elif event.type == "verification":
        findings = "; ".join(p.get("problems", []) + p.get("doubts", []))[:200]
        detail = (f"sent back: {findings}" if p.get("sent_back", not p.get("ok"))
                  else "passed" + (f" with notes: {findings}" if findings else ""))
    elif event.type == "final_answer":
        detail = f"tokens in/out {p.get('input_tokens')}/{p.get('output_tokens')}"
    elif event.type == "run_finished":
        s = p.get("summary", {})
        detail = (f"{p.get('seconds')}s, {s.get('tool_calls')} tool calls ({s.get('failed_calls')} failed), "
                  f"{s.get('verified_sources')}/{s.get('sources')} sources verified")
    elif event.type in ("error", "plan", "tool_loaded", "mcp_connected"):
        detail = str(p.get("message") or p.get("plan") or p.get("tool") or p.get("server"))[:200]
    return [t, event.type, detail]


def _sources_md(sources: list[dict]) -> str:
    if not sources:
        return "_No sources yet._"
    lines = ["**Sources** (✓ = read or from an API, not only a search snippet)"]
    for s in sources:
        title = str(s.get("title") or s["url"]).replace("[", "(").replace("]", ")")[:90]
        lines.append(f"- **{s['id']}** {s['kind']}{' ✓' if s.get('verified') else ''}: [{title}]({s['url']})")
    return "\n".join(lines)


def _pending_rows():
    def short(text: str) -> str:  # the box below the table shows all of it
        return text if len(text) <= 80 else text[:80] + "… (all of it below)"

    return [[a.id, a.tool_name, short(a.summary), time.strftime("%H:%M:%S", time.localtime(a.created))]
            for a in confirmations.list_pending()]


def _pending_details() -> str:
    return ("\n\n" + "-" * 40 + "\n\n").join(a.details for a in confirmations.list_pending())


def _copy_uploads(files: list) -> list[str]:
    target = get_settings().workspace_dir / "uploads"
    if files and get_settings().public_mode:  # visitors must not overwrite or guess each other's files
        target = target / uuid.uuid4().hex
    target.mkdir(parents=True, exist_ok=True)
    out = []
    for f in files or []:
        src = Path(f if isinstance(f, str) else f.get("path", ""))
        if not src.is_file():
            continue
        dest = target / src.name
        shutil.copy2(src, dest)
        out.append(str(dest.relative_to(get_settings().workspace_dir.parent)).replace("\\", "/"))
    return out


def chat(message, history, model, profile, temperature, max_steps, selection_mode, max_tools, categories,
         allow_internet, mcp_servers, verify, request: gr.Request):
    from core.execution_manager import RunOptions

    history = list(history or [])
    text = (message or {}).get("text", "") if isinstance(message, dict) else str(message or "")
    files = _copy_uploads((message or {}).get("files", []) if isinstance(message, dict) else [])
    if not text.strip():
        yield history, gr.update(), gr.update(), gr.update(), gr.update(), gr.update(value=None)
        return
    history.append({"role": "user", "content": text + ("".join(f"\n\n📎 {f}" for f in files))})
    history.append({"role": "assistant", "content": "", "metadata": {"title": "⏳ Working…", "status": "pending"}})
    rows, visited, sources = [], set(), []
    yield history, rows, architecture_svg(["request"]), _sources_md([]), _pending_rows(), gr.update(value=None)

    session = session_for(request)
    options = RunOptions(profile=profile, model=model, temperature=temperature, max_steps=int(max_steps),
                         selection_mode=selection_mode, max_tools=int(max_tools),
                         categories=list(categories) if categories else None, allow_internet=allow_internet,
                         mcp_servers=list(mcp_servers or []), files=files, verify=verify)
    if profile == "custom":
        options.categories = None
    for event in session.run(text, options):
        rows.append(_event_row(event))
        active = event_nodes(event.type, event.payload)
        visited.update(active)
        p = event.payload
        if event.type == "tools_selected":
            names = ", ".join(t["name"] for t in p.get("tools", []))
            history.insert(-1, {"role": "assistant", "content": f"Mode `{p.get('mode')}`: {names}",
                                "metadata": {"title": f"🧰 Selected {len(p.get('tools', []))} tools"}})
        elif event.type == "step":
            body = f"```python\n{p.get('code') or ''}\n```\n"
            if p.get("observations"):
                body += f"\n**Observations**\n```\n{p['observations'][:1500]}\n```"
            if p.get("error"):
                body += f"\n**Error:** {p['error'][:800]}"
            history.insert(-1, {"role": "assistant", "content": body,
                                "metadata": {"title": f"🔧 Step {p.get('step')} ({p.get('seconds')}s)"}})
        elif event.type == "verification" and p.get("sent_back", not p.get("ok")):
            history.insert(-1, {"role": "assistant",
                                "content": "\n".join(f"- {x}" for x in p.get("problems", []) + p.get("doubts", [])),
                                "metadata": {"title": "🔎 Verification sent the answer back"}})
        elif event.type == "run_finished":
            history[-1] = {"role": "assistant", "content": p.get("answer") or "(no answer)"}
            sources = p.get("sources", [])
        error = event.type == "error"
        yield (history, rows, architecture_svg(active, visited, error), _sources_md(sources), _pending_rows(),
               gr.update())


def stop_run(request: gr.Request):
    session_for(request).stop()
    return "Stop requested; the agent stops after its current step."


def clear_chat(request: gr.Request):
    session_for(request).reset()
    return [], [], architecture_svg(), _sources_md([]), ""


def decide(action_id: str, approve: bool):
    if not action_id.strip():
        return "Enter the id from the table.", _pending_rows()
    result = confirmations.decide(action_id.strip(), approve)
    return redact(str(result))[:3000], _pending_rows()


# ---------------------------------------------------------------------------------------------------------------
# Tool explorer.
def tool_rows(query: str = "", category: str = "all", status: str = "all"):
    reg = registry()
    specs = reg.search(query, None if category == "all" else category, limit=500) if query else reg.all()
    rows = []
    for s in sorted(specs, key=lambda s: (s.category, s.name)):
        if category != "all" and s.category != category:
            continue
        ok, why = s.availability()
        state = "disabled" if not s.enabled else ("ready" if ok else "unavailable")
        if status != "all" and state != status:
            continue
        auth = ", ".join(s.api_key_env) or ("optional " + ", ".join(s.optional_key_env) if s.optional_key_env else "none")
        rows.append([s.name, s.category, state, s.risk_level, auth, s.source, s.description[:140]])
    return rows


def tool_details(name: str):
    from interfaces.cli import EXAMPLE_ARGS

    if not name or name not in registry():
        return "", "{}", gr.update(value=False)
    spec = registry().get(name)
    info = spec.to_dict()
    lines = [f"### {spec.name}", spec.tool.description, "",
             f"**Category** {spec.category} · **provider** {spec.provider or '-'} · **risk** {spec.risk_level} · "
             f"**network** {spec.requires_network} · **free** {spec.free} · **source** {spec.source}",
             f"**Credentials** {', '.join(spec.api_key_env) or '-'} (optional: {', '.join(spec.optional_key_env) or '-'})",
             f"**Python packages** {', '.join(spec.dependencies) or '-'} · **programs** {', '.join(spec.executables) or '-'}",
             f"**Writes** local={spec.writes_local} external={spec.writes_external}",
             f"**Status** {'ready' if info['available'] else 'unavailable: ' + '; '.join(info['problems'])}",
             "", "**Arguments**", "```json", json.dumps(spec.inputs, indent=2, ensure_ascii=False), "```",
             f"**Returns** {spec.tool.output_type}"]
    if spec.reference:
        lines.append(f"**Reference** {spec.reference}")
    example = EXAMPLE_ARGS.get(name) or {k: "" for k, v in spec.inputs.items() if not v.get("nullable")}
    return "\n".join(lines), json.dumps(example, indent=2, ensure_ascii=False), gr.update(value=spec.enabled)


def toggle_tool(name: str, enabled: bool, query, category, status):
    if name and name in registry() and not get_settings().public_mode:  # the registry is shared by all visitors
        registry().set_enabled(name, bool(enabled))
    return tool_rows(query, category, status)


def test_tool(name: str, args_json: str):
    if not name or name not in registry():
        return "Pick a tool first."
    try:
        kwargs = json.loads(args_json or "{}")
    except json.JSONDecodeError as e:
        return f"Arguments are not valid JSON: {e}"
    context = RunContext(task=f"manual test of {name}")
    token = set_current_run(context)
    started = time.time()
    try:
        result = registry().get(name).tool(**kwargs)
    except Exception as e:  # wrong argument names, ...
        result = f"{type(e).__name__}: {e}"
    finally:
        reset_current_run(token)
    took = time.time() - started
    sources = "\n".join(f"- [{s.id}] {s.kind}: {s.url}" for s in context.sources.values())
    return f"_{took:.2f}s_\n\n```\n{str(result)[:12000]}\n```" + (f"\n\n**Sources**\n{sources}" if sources else "")


# ---------------------------------------------------------------------------------------------------------------
# MCP.
def mcp_rows():
    return [[s["name"], s["transport"], "yes" if s["enabled"] else "no", s["status"], s["permissions"],
             len(s["tools"]), s["description"][:120]] for s in mcp_manager().status()]


def mcp_action(name: str, connect: bool):
    if get_settings().public_mode:
        return "MCP connections are turned off in public mode.", mcp_rows()
    if not name:
        return "Pick a server.", mcp_rows()
    try:
        if connect:
            tools = mcp_manager().connect(name, registry())
            msg = f"Connected {name}: {', '.join(tools) or 'no tools passed the filters'}"
        else:
            mcp_manager().disconnect(name, registry())
            msg = f"Disconnected {name}."
    except Exception as e:
        msg = f"{type(e).__name__}: {redact(str(e))}"
    return msg, mcp_rows()


# ---------------------------------------------------------------------------------------------------------------
# Knowledge base (RAG).
def _kb():
    from rag.retriever import get_knowledge_base

    return get_knowledge_base()


KB_PUBLIC = "The knowledge base is turned off in public mode."


def kb_rows():
    if get_settings().public_mode:
        return []
    return [[c["name"], c["documents"], c["chunks"], ", ".join(c["embedding_models"]) or "none",
             c["chunks_without_vectors"]] for c in _kb().collections()]


def _kb_report(report: dict) -> str:
    lines = [f"**{report['collection']}**: added {len(report['added'])}, unchanged {len(report['unchanged'])}, "
             f"failed {len(report['failed'])}, {report['chunks']} new chunks."]
    lines += [f"- ✓ {a}" for a in report["added"][:30]] + [f"- ✗ {f}" for f in report["failed"][:10]]
    lines += [f"- _{n}_" for n in report["notes"]]
    return "\n".join(lines)


def kb_upload(files, collection: str):
    from rag.retriever import collection_name

    if get_settings().public_mode:
        return KB_PUBLIC, []
    if not files:
        return "Choose files first.", kb_rows()
    try:
        name = collection_name(collection or "default")  # checked before it becomes part of a path
        folder = get_settings().workspace_dir / "knowledge" / name
        folder.mkdir(parents=True, exist_ok=True)
        messages = []
        for f in files:
            path = Path(getattr(f, "name", f))
            target = folder / path.name
            shutil.copy(path, target)
            messages.append(_kb_report(_kb().add(str(target), name)))
        return "\n\n".join(messages), kb_rows()
    except Exception as e:
        return f"{type(e).__name__}: {redact(str(e))}", kb_rows()


def kb_add_path(path: str, collection: str):
    if get_settings().public_mode:
        return KB_PUBLIC, []
    if not path.strip():
        return "Enter a file, folder or URL.", kb_rows()
    try:
        return _kb_report(_kb().add(path.strip(), collection or "default")), kb_rows()
    except Exception as e:
        return f"{type(e).__name__}: {redact(str(e))}", kb_rows()


def kb_query(query: str, collection: str, mode: str, rerank: bool, k: int):
    if get_settings().public_mode:
        return KB_PUBLIC
    if not query.strip():
        return "Type a question."
    started = time.time()
    try:
        result = _kb().search(query, collection or "default", k=int(k), mode=mode, rerank=rerank)
    except Exception as e:
        return f"{type(e).__name__}: {redact(str(e))}"
    out = [f"_{len(result.hits)} passages in {time.time() - started:.2f}s · {result.mode}"
           f"{' + rerank' if result.reranked else ''}_"]
    out += [f"> {n}" for n in result.notes]
    for i, h in enumerate(result.hits, 1):
        signals = ", ".join(f"{k} {v:g}" if isinstance(v, float) else f"{k} #{v}" for k, v in h.signals.items())
        out.append(f"**{i}. {h.location}** · `{signals}`\n\n{h.chunk['text'][:1200]}\n\n<sub>{h.chunk['source']}</sub>")
    return "\n\n---\n\n".join(out)


# ---------------------------------------------------------------------------------------------------------------
def build_app() -> gr.Blocks:
    from agents.model_factory import list_models

    settings = get_settings()
    reg = registry()
    models = list_models()
    model_choices = [(f"{m['name']} {'✓' if m['ready'] else '✗'}", m["name"]) for m in models]
    profiles = list(settings.agents.get("profiles", {}))
    enabled_mcp = [s["name"] for s in mcp_manager().status() if s["enabled"]]
    model_info = "\n".join(f"- **{m['name']}** ({m['provider']}): {m['status']}" for m in models)
    public = settings.public_mode

    with gr.Blocks(title="Research Agent", fill_height=True) as demo:
        with gr.Sidebar(label="Settings", open=True, width=330):
            gr.Markdown("### Agent settings" + ("\n**Public mode:** risky tools are off." if public else ""))
            model = gr.Dropdown(model_choices, value=default_model(), label="Model")
            profile = gr.Dropdown(profiles, value=settings.agents.get("default_profile", "general"), label="Profile")
            temperature = gr.Slider(0, 1.5, value=0.2, step=0.05, label="Temperature")
            max_steps = gr.Slider(1, 30, value=settings.max_steps, step=1, label="Max steps")
            selection_mode = gr.Dropdown(["keyword", "category", "semantic", "llm", "all"], value="keyword",
                                         label="Tool selection")
            max_tools = gr.Slider(3, 20, value=8, step=1, label="Max tools per request")
            categories = gr.CheckboxGroup([c for c in CATEGORIES if c != "meta"], value=[],
                                          label="Categories (empty = the profile's)")
            allow_internet = gr.Checkbox(True, label="Allow internet")
            verify = gr.Checkbox(True, label="Verify answers")
            mcp_servers = gr.CheckboxGroup(enabled_mcp, value=[], label="MCP servers for this run",
                                           interactive=not public)
            with gr.Accordion("Model status", open=False):
                gr.Markdown(model_info)

        with gr.Tabs():
            with gr.Tab("Chat"):
                with gr.Row():
                    with gr.Column(scale=3):
                        chatbot = gr.Chatbot(height=560, label="Conversation", layout="bubble",
                                             placeholder="Ask a question. Steps, tool calls and checks appear here.")
                        box = gr.MultimodalTextbox(placeholder="Ask something, or attach files…", file_count="multiple",
                                                   show_label=False, sources=["upload"])
                        with gr.Row():
                            stop_btn = gr.Button("■ Stop", variant="secondary")
                            clear_btn = gr.Button("Clear", variant="secondary")
                            status = gr.Markdown("")
                    with gr.Column(scale=2):
                        arch = gr.HTML(architecture_svg(), elem_id="arch", label="Architecture (live)")
                        with gr.Accordion("Pending actions (need your approval)", open=True):
                            pending = gr.Dataframe(headers=["id", "tool", "action", "time"], value=_pending_rows(),
                                                   interactive=False, wrap=True)
                            pending_text = gr.Textbox(label="Full content of the waiting requests", value=_pending_details(),
                                                      interactive=False, lines=4, max_lines=20, autoscroll=False)
                            with gr.Row():
                                action_id = gr.Textbox(label="Request id", scale=2)
                                approve_btn = gr.Button("Approve", variant="primary", scale=1)
                                reject_btn = gr.Button("Reject", variant="stop", scale=1)
                            decision = gr.Markdown("")
                        sources = gr.Markdown(_sources_md([]), label="Sources")

            with gr.Tab("Execution monitor"):
                events = gr.Dataframe(headers=["time", "event", "detail"], value=[], interactive=False, wrap=True,
                                      elem_classes="event-table", max_height=700)

            with gr.Tab("Tool explorer"):
                with gr.Row():
                    query = gr.Textbox(label="Search", placeholder="weather, papers, pdf …", scale=3)
                    category = gr.Dropdown(["all"] + list(CATEGORIES), value="all", label="Category", scale=1)
                    state = gr.Dropdown(["all", "ready", "unavailable", "disabled"], value="all", label="Status", scale=1)
                table = gr.Dataframe(headers=["name", "category", "status", "risk", "credentials", "source",
                                              "description"], value=tool_rows(), interactive=False, wrap=True,
                                     max_height=380, show_search="none")
                with gr.Row():
                    with gr.Column(scale=1):
                        tool_name = gr.Dropdown(sorted(s.name for s in reg.all()), label="Tool", allow_custom_value=True)
                        enabled = gr.Checkbox(True, label="Enabled")
                        tool_args = gr.Code("{}", language="json", label="Arguments (JSON)")
                        test_btn = gr.Button("Run test", variant="primary")
                    with gr.Column(scale=2):
                        details = gr.Markdown("")
                        test_out = gr.Markdown("")

            with gr.Tab("MCP servers"):
                gr.Markdown("Only servers enabled in `config/mcp_servers.yaml` can start. Tools appear as "
                            "`server__tool` in the registry once connected.")
                mcp_table = gr.Dataframe(headers=["name", "transport", "enabled", "status", "permissions", "tools",
                                                  "description"], value=mcp_rows(), interactive=False, wrap=True)
                with gr.Row():
                    mcp_name = gr.Dropdown([s["name"] for s in mcp_manager().status()], label="Server")
                    connect_btn = gr.Button("Connect", variant="primary", interactive=not public)
                    disconnect_btn = gr.Button("Disconnect", interactive=not public)
                mcp_msg = gr.Markdown("")

            with gr.Tab("Knowledge base"):
                gr.Markdown("Index your own documents for retrieval-augmented answers. In chat, use the "
                            "**knowledge** profile or ask about \"my documents\". Search = BM25 + embeddings "
                            "(reciprocal rank fusion) + reranking by your local model.")
                kb_table = gr.Dataframe(headers=["collection", "documents", "chunks", "vectors", "waiting for vectors"],
                                        value=kb_rows(), interactive=False)
                with gr.Row():
                    kb_collection = gr.Textbox("default", label="Collection", scale=1)
                    kb_path = gr.Textbox(label="File, folder or URL", placeholder="workspace/papers", scale=3)
                    kb_add_btn = gr.Button("Add path", scale=1)
                kb_files = gr.File(file_count="multiple", label="Upload documents (PDF, DOCX, PPTX, XLSX, HTML, MD, TXT)")
                kb_msg = gr.Markdown("")
                with gr.Row():
                    kb_q = gr.Textbox(label="Test a query", scale=4)
                    kb_mode = gr.Dropdown(["hybrid", "bm25", "dense"], value="hybrid", label="Retrieval", scale=1)
                    kb_rerank = gr.Checkbox(True, label="Rerank", scale=1)
                    kb_k = gr.Slider(1, 10, 5, step=1, label="Passages", scale=1)
                kb_results = gr.Markdown("")

        timer = gr.Timer(3)
        timer.tick(lambda: (_pending_rows(), _pending_details()), outputs=[pending, pending_text])

        run_inputs = [box, chatbot, model, profile, temperature, max_steps, selection_mode, max_tools, categories,
                      allow_internet, mcp_servers, verify]
        run_outputs = [chatbot, events, arch, sources, pending, box]
        run_event = box.submit(chat, run_inputs, run_outputs)
        stop_btn.click(stop_run, None, status)
        clear_btn.click(clear_chat, None, [chatbot, events, arch, sources, status], cancels=[run_event])
        approve_btn.click(lambda i: decide(i, True), action_id, [decision, pending])
        reject_btn.click(lambda i: decide(i, False), action_id, [decision, pending])

        filters = [query, category, state]
        for comp in filters:
            comp.change(tool_rows, filters, table)
        tool_name.change(tool_details, tool_name, [details, tool_args, enabled])
        enabled.input(toggle_tool, [tool_name, enabled] + filters, table)
        test_btn.click(test_tool, [tool_name, tool_args], test_out)
        connect_btn.click(lambda n: mcp_action(n, True), mcp_name, [mcp_msg, mcp_table])
        disconnect_btn.click(lambda n: mcp_action(n, False), mcp_name, [mcp_msg, mcp_table])
        kb_files.upload(kb_upload, [kb_files, kb_collection], [kb_msg, kb_table])
        kb_add_btn.click(kb_add_path, [kb_path, kb_collection], [kb_msg, kb_table])
        kb_q.submit(kb_query, [kb_q, kb_collection, kb_mode, kb_rerank, kb_k], kb_results)

        def _pick_row(evt: gr.SelectData):
            row = evt.row_value or []
            return gr.update(value=row[0]) if row else gr.update()

        table.select(_pick_row, None, tool_name)
    return demo


def launch(port: int | None = None, share: bool = False) -> None:
    import sys

    for stream in (sys.stdout, sys.stderr):  # smolagents prints Unicode; a Windows console or log file may be cp1252
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    setup_logging()
    settings = get_settings()
    settings.ensure_dirs()
    demo = build_app()
    on_space = settings.on_hf_space
    demo.queue(default_concurrency_limit=4).launch(
        server_name="0.0.0.0" if on_space else os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=port or int(os.environ.get("GRADIO_SERVER_PORT", 7860 if on_space else 7871)),
        share=share, theme=make_theme(), css=CSS, show_error=True,
        allowed_paths=[] if settings.public_mode or share else [str(settings.outputs_dir)])
