"""Choose a small set of relevant tools for each request instead of giving the model every tool.

Why: every tool's name, description and arguments go into the prompt. Fifty tools cost thousands of tokens and make
small local models pick the wrong one. So for each request we choose about 3-10 tools.

Strategies (tools.yaml -> selection.mode, or a profile's `selection_mode`, or the UI):

    manual    only the profile's `always` list
    category  every usable tool in the profile's categories (capped at max_tools)
    keyword   (default) score each tool by word overlap between the request and the tool's name, tags and
              description, plus category hints ("paper" -> research) and the profile's boost_tags
    semantic  cosine similarity of sentence embeddings (needs `pip install sentence-transformers`); falls back to
              keyword when the package is missing
    llm       ask the model to pick tool names from a short catalog (one extra model call); falls back to keyword
    all       everything usable (for debugging only)

The profile's `always` tools are always included. With selection.allow_discovery, the agent also gets two small
meta tools, `find_tools` and `load_tool`, so it can add a tool during the run when the first choice was not enough.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field

from config.settings import get_settings
from core.observation import current_run
from core.tool_registry import ToolRegistry, ToolSpec, agent_tool

log = logging.getLogger("agent.selector")

# Words in a request that point to a category, even if no tool description contains them.
CATEGORY_HINTS = {
    "internet": "web internet online search google news headline latest today current weather forecast temperature "
                "rain wind time timezone clock date exchange currency rate euro dollar lira location map city country "
                "wikipedia image video rss feed browse website url page holiday",
    "research": "paper papers arxiv article literature survey review citation citations cite reference references "
                "doi bibtex journal conference author authors scholar semantic openalex crossref pubmed study "
                "studies github repository repo implementation code huggingface hub model models dataset datasets "
                "benchmark sota state-of-the-art preprint abstract",
    "local": "file files folder directory read write save csv excel xlsx json pdf docx word powerpoint pptx markdown "
             "document sql sqlite database table query calculate compute math statistics mean plot chart graph "
             "visualize python code run image images resize crop ocr gpu cuda vram pytorch torch parameters "
             "dataset training log metrics dice iou accuracy experiment",
    "applications": "email gmail mail inbox calendar meeting event schedule drive docs sheets spreadsheet notion "
                    "slack discord message channel issue",
}

_WORD = re.compile(r"[a-z0-9][a-z0-9\-\.]*")
_STOP = set("a an the of for to in on and or with about from by is are be what which who how find get me my "
            "please show give list some any can you this that it at as into using use do does".split())


# Everyday words that should reach a tool whose name and tags use a more technical word.
SYNONYMS = {
    "currency": "dollar dollars euro euros lira liras pound pounds yen usd eur try gbp jpy chf franc rupee ruble "
                "yuan rmb bitcoin forex",
    "weather": "rain raining rainy snow sunny cloudy hot cold temperature forecast umbrella wind humid",
    "datetime": "clock o'clock tonight tomorrow yesterday",
    "papers": "paper publication publications preprint preprints literature",
    "github": "repo repos repository repositories implementation",
    "pdf": "pdfs",
    "chart": "plot graph figure",
    "email": "mail inbox gmail",
    "knowledge": "notes notebook thesis kb rag indexed library uploaded corpus manuals handbook",
}
_EXPAND = {w: key for key, words in SYNONYMS.items() for w in words.split()}


def tokenize(text: str) -> list[str]:
    words = []
    for w in _WORD.findall(text.lower().replace("_", " ")):
        w = w.strip(".-")
        if not w or w in _STOP:
            continue
        words.append(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w)
    return words


@dataclass
class Selection:
    tools: list[ToolSpec]
    mode: str
    scores: dict[str, float] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    note: str = ""

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tools]


class ToolSelector:
    def __init__(self, registry: ToolRegistry, model=None):
        self.registry = registry
        self.model = model  # only needed for the llm strategy
        self._embeddings: dict[str, list[float]] = {}
        self._encoder = None

    def select(self, task: str, profile: dict, mode: str | None = None, max_tools: int | None = None,
               categories: list[str] | None = None, manual: list[str] | None = None) -> Selection:
        cfg = get_settings().tools.get("selection", {})
        mode = mode or profile.get("selection_mode") or cfg.get("mode", "keyword")
        limit = int(max_tools or profile.get("max_tools") or cfg.get("max_tools", 8))
        cats = categories if categories is not None else (profile.get("categories") or None)
        usable = {s.name: s for s in self.registry.usable(cats)}
        always_all = {s.name: s for s in self.registry.usable()}
        always = [always_all[n] for n in (manual or profile.get("always", [])) if n in always_all]
        reasons = {s.name: "always included by the profile" for s in always}
        if mode == "manual":
            return Selection(always[: max(limit, len(always))], "manual", reasons=reasons)
        if mode == "all":
            return Selection(list(always_all.values()), "all", reasons={n: "all mode" for n in always_all})

        candidates = [s for n, s in usable.items() if n not in reasons]
        note = ""
        if mode == "category":
            ranked = [(1.0, s) for s in candidates]
        elif mode == "semantic":
            ranked, note = self._semantic(task, candidates)
        elif mode == "llm":
            ranked, note = self._llm(task, candidates)
        else:
            mode, ranked = "keyword", self._keyword(task, candidates, profile.get("boost_tags", []))
        min_score = float(cfg.get("min_score", 0.5)) if mode == "keyword" else 0.0
        chosen = list(always)
        scores = {}
        for score, spec in ranked:
            if len(chosen) >= limit:
                break
            if score < min_score:
                continue
            chosen.append(spec)
            scores[spec.name] = round(score, 2)
            reasons[spec.name] = f"{mode} score {score:.2f}"
        return Selection(chosen, mode, scores, reasons, note)

    # ---- strategies ----------------------------------------------------------------------------------------
    def _keyword(self, task: str, candidates: list[ToolSpec], boost_tags: list[str]) -> list[tuple[float, ToolSpec]]:
        words = tokenize(task)
        if not words:
            return []
        words += [_EXPAND[w] for w in words if w in _EXPAND and _EXPAND[w] not in words]
        wanted_cats = {cat: sum(w in tokenize(hints) for w in words) for cat, hints in CATEGORY_HINTS.items()}
        ranked = []
        for spec in candidates:
            name_words = set(tokenize(spec.name))
            tag_words = set(tokenize(" ".join(spec.tags)))
            desc_words = set(tokenize(spec.description))
            score = 0.0
            for w in words:
                if w in name_words:
                    score += 3.0
                if w in tag_words:
                    score += 2.0
                if w in desc_words:
                    score += 1.0
                if spec.provider and w in spec.provider.lower():
                    score += 1.5
            score += 0.6 * min(wanted_cats.get(spec.category, 0), 3)
            if score and set(tokenize(" ".join(boost_tags))) & tag_words:
                score *= 1.3
            ranked.append((score / math.sqrt(1 + len(desc_words) / 25), spec))
        ranked.sort(key=lambda x: -x[0])
        return ranked

    def _semantic(self, task: str, candidates: list[ToolSpec]):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            return self._keyword(task, candidates, []), "sentence-transformers is not installed; used keyword mode"
        if self._encoder is None:
            self._encoder = SentenceTransformer(get_settings().tools["selection"].get("semantic_model"))
        texts = [f"{s.name}: {s.description} ({', '.join(s.tags)})" for s in candidates]
        missing = [t for t in texts if t not in self._embeddings]
        if missing:
            for text, vec in zip(missing, self._encoder.encode(missing, normalize_embeddings=True)):
                self._embeddings[text] = list(map(float, vec))
        query = self._encoder.encode([task], normalize_embeddings=True)[0]
        ranked = [(float(sum(a * b for a, b in zip(query, self._embeddings[t]))), s) for t, s in zip(texts, candidates)]
        ranked.sort(key=lambda x: -x[0])
        return ranked, ""

    def _llm(self, task: str, candidates: list[ToolSpec]):
        if self.model is None:
            return self._keyword(task, candidates, []), "no model for llm selection; used keyword mode"
        from prompts import load_prompt
        from smolagents.models import ChatMessage, MessageRole

        catalog = "\n".join(f"- {s.name}: {s.description[:140]}" for s in candidates)
        prompt = load_prompt("tool_selection_prompt")["instructions"].format(task=task, catalog=catalog)
        try:
            reply = self.model.generate([ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": prompt}])])
            text = reply.content if isinstance(reply.content, str) else reply.content[0]["text"]
            names = json.loads(re.search(r"\[.*?\]", text, re.S).group(0))
        except Exception as e:
            log.warning("llm tool selection failed: %s", e)
            return self._keyword(task, candidates, []), f"llm selection failed ({type(e).__name__}); used keyword mode"
        by_name = {s.name: s for s in candidates}
        ranked = [(1.0 - i * 0.01, by_name[n]) for i, n in enumerate(names) if n in by_name]
        return ranked, ""


# ---- discovery during a run ----------------------------------------------------------------------------------
_active_registry: dict = {"registry": None}


def set_active_registry(registry: ToolRegistry) -> None:
    _active_registry["registry"] = registry


def _registry() -> ToolRegistry:
    return _active_registry["registry"] or ToolRegistry.default()


@agent_tool(category="meta", provider="registry", tags=["tools", "discovery"], requires_network=False)
def find_tools(query: str, category: str = "") -> str:
    """Searches the catalog of tools that are not loaded yet. Use it when none of your tools fits the task.

    Args:
        query: What the tool should do, e.g. 'exchange rate' or 'read excel file'.
        category: Optional: internet, research, local or applications.
    """
    registry = _registry()
    loaded = set(getattr(current_run().agent, "tools", {}) or {})
    usable = {s.name for s in registry.usable()}
    found = [s for s in registry.search(query, category or None, limit=8) if s.name in usable and s.name not in loaded]
    if not found:
        return f"No other usable tool matches '{query}'."
    lines = [f"- {s.name} ({s.category}): {s.description}" for s in found]
    return "Tools you can add with load_tool(name):\n" + "\n".join(lines)


@agent_tool(category="meta", provider="registry", tags=["tools", "discovery"], requires_network=False)
def load_tool(name: str) -> str:
    """Adds a tool from the catalog to this run, so you can call it in your next code step.

    Args:
        name: The exact tool name returned by find_tools.
    """
    return add_tool_to_agent(name)


def add_tool_to_agent(name: str) -> str:
    """Give the running agent one more tool from the registry, if the policy and the run's options allow it."""
    registry = _registry()
    run = current_run()
    agent = run.agent
    if name not in registry:
        return f"There is no tool named '{name}'. Use find_tools first."
    spec = registry.get(name)
    if spec not in registry.usable():
        ok, problems = spec.availability()
        return f"'{name}' cannot be used now: {', '.join(problems) or 'disabled or not allowed by the policy'}."
    if run.allow_internet is False and spec.requires_network:
        return f"'{name}' needs the internet, which is switched off for this run."
    if agent is None:
        return f"'{name}' exists, but there is no running agent to add it to."
    if name not in agent.tools:
        agent.tools[name] = spec.tool
        agent.python_executor.send_tools({**agent.tools})
        run.emit("tool_loaded", tool=name, category=spec.category)
    args = ", ".join(f"{k}: {v.get('type')}" for k, v in spec.inputs.items())
    return f"Loaded {name}({args}) -> {spec.tool.output_type}. {spec.tool.description}"

