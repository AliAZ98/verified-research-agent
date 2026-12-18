"""Runs the 12 example tasks from the project brief with a real model and writes a summary.

    python examples/run_examples.py                 # all tasks, default model (Ollama qwen3.5-research)
    python examples/run_examples.py 1 3 11          # only some tasks
    python examples/run_examples.py --model openai-gpt

Results go to outputs/examples/<timestamp>.json and .md: for every task the tools that were called, failures,
sources, verification problems, time and the answer. Task 12 switches every web-search provider off on purpose to
show how the agent recovers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import get_settings  # noqa: E402
from core.execution_manager import AgentSession, RunOptions  # noqa: E402
from core.logging_setup import setup_logging  # noqa: E402

DEMO = "workspace/demo"
TASKS = {
    1: ("What is the current weather in Istanbul?", "general"),
    2: ("Find the latest news about NVIDIA GPUs and provide source URLs.", "internet"),
    3: ("Find five recent papers about conformal prediction in medical image segmentation.", "research"),
    4: ("Search GitHub for implementations of MedNeXt, SwinUNETR, and nnU-Net.", "coding"),
    5: (f"Read the local PDF {DEMO}/paper.pdf and summarize its methodology.", "general"),
    6: (f"Load the CSV file {DEMO}/train_log.csv and visualize its statistics.", "data_analysis"),
    7: ("Inspect my available GPU memory and PyTorch environment.", "computer_vision"),
    8: ("Find the SegFormer paper, retrieve its official implementation, and compare the paper's abstract with the "
        "repository README.", "research"),
    9: ("Retrieve current USD exchange rates to EUR, TRY and JPY using a public API.", "general"),
    10: ("Search for Hugging Face image-segmentation models suitable for fine-tuning on a 16 GB GPU and estimate "
         "their memory needs.", "computer_vision"),
    11: ("Research recent work on uncertainty estimation for medical image segmentation using at least two "
         "scholarly sources, and generate a Markdown report with references.", "research"),
    12: ("Find the latest news about NVIDIA GPUs and provide source URLs.", "internet"),  # with search switched off
}


def prepare_demo_files() -> None:
    """Task 5 needs a local PDF: download a small open-access arXiv paper once (nnU-Net, 2018)."""
    pdf = ROOT / DEMO / "paper.pdf"
    if not pdf.exists():
        from core import http

        pdf.parent.mkdir(parents=True, exist_ok=True)
        pdf.write_bytes(http.request("GET", "https://arxiv.org/pdf/1809.10486", cache_ttl=0).content)


def break_search():
    """Make every search provider fail, as if DuckDuckGo/SearXNG/Tavily/Firecrawl were all down."""
    import tools.internet.news as news
    import tools.internet.search as search
    from core.exceptions import ProviderUnavailableError

    def down(*args, **kwargs):
        raise ProviderUnavailableError("simulated outage")

    saved = {n: getattr(search, n) for n in ("_ddgs", "_searxng", "_tavily", "_firecrawl")}
    for n in saved:
        setattr(search, n, down)
    saved_news = getattr(news, "_ddgs_news", None)
    if saved_news:
        news._ddgs_news = down
    return lambda: ([setattr(search, n, f) for n, f in saved.items()],
                    saved_news and setattr(news, "_ddgs_news", saved_news))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="*", type=int, default=list(TASKS))
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-steps", type=int, default=10)
    args = parser.parse_args()
    setup_logging()
    prepare_demo_files()
    session = AgentSession()
    results = []
    for number in args.tasks:
        task, profile = TASKS[number]
        restore = break_search() if number == 12 else None
        started = time.time()
        try:
            final = session.run_sync(task, RunOptions(profile=profile, model=args.model, max_steps=args.max_steps))
        finally:
            if restore:
                restore()
        session.reset()
        obs = final.get("observations", [])
        results.append({
            "task": number, "request": task, "profile": profile, "seconds": round(time.time() - started, 1),
            "tools": [o["tool_name"] for o in obs], "failed": [o["tool_name"] for o in obs if not o["success"]],
            "sources": len(final.get("sources", [])),
            "verified_sources": sum(s.get("verified", False) for s in final.get("sources", [])),
            "problems": (final.get("report") or {}).get("problems", []), "error": final.get("error"),
            "answer": final.get("answer", ""),
        })
        r = results[-1]
        print(f"[{number:2}] {r['seconds']:6.1f}s tools={r['tools']} failed={r['failed']} "
              f"sources={r['verified_sources']}/{r['sources']} error={r['error']}")
    out = get_settings().outputs_dir / "examples"
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out / f"{stamp}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [f"# Example task run {stamp}\n"]
    for r in results:
        md += [f"## Task {r['task']}: {r['request']}", f"- profile {r['profile']}, {r['seconds']}s",
               f"- tools: {', '.join(r['tools']) or 'none'}; failed: {', '.join(r['failed']) or 'none'}",
               f"- sources: {r['verified_sources']} verified of {r['sources']}", "", r["answer"], ""]
    (out / f"{stamp}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Saved {out / stamp}.json and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
