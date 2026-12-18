"""Exercise 10, reference solution."""

from __future__ import annotations

import re


def score_run(run: dict, expectation: dict) -> dict:
    answer = run.get("answer") or ""
    expected = expectation.get("tools", [])
    called = set(run.get("tools", []))
    recall = sum(t in called for t in expected) / len(expected) if expected else 1.0
    contains_ok = all(s.lower() in answer.lower() for s in expectation.get("contains", []))
    forbidden_ok = not any(re.search(p, answer) for p in expectation.get("forbidden", []))
    limit = expectation.get("max_seconds")
    fast_enough = limit is None or run.get("seconds", 0) <= limit
    score = {"tool_recall": recall, "contains_ok": contains_ok, "forbidden_ok": forbidden_ok,
             "fast_enough": fast_enough, "cited": bool(re.search(r"\[S\d+\]", answer))}
    score["passed"] = (not run.get("error") and recall == 1.0 and contains_ok and forbidden_ok and fast_enough)
    return score


def summarize(scores: list[dict]) -> dict:
    n = len(scores)
    if not n:
        return {"n": 0, "pass_rate": 0.0, "mean_tool_recall": 0.0, "citation_rate": 0.0}
    return {"n": n, "pass_rate": round(sum(s["passed"] for s in scores) / n, 2),
            "mean_tool_recall": round(sum(s["tool_recall"] for s in scores) / n, 2),
            "citation_rate": round(sum(s["cited"] for s in scores) / n, 2)}


def compare(a: dict, b: dict) -> str:
    ka, kb = (a["pass_rate"], a["mean_tool_recall"]), (b["pass_rate"], b["mean_tool_recall"])
    return "a" if ka > kb else "b" if kb > ka else "tie"
