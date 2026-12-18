# 10 · Agent evaluation

## Learning objectives
- Turn "does my agent work?" into numbers: task success, correct tool use, citation rate, cost and time.
- Write checks that do not need another LLM: expected tools, required facts, forbidden patterns.
- Compare two configurations (models, selection modes, prompts) on the same task set.

## Concept
A demo is one lucky run; an evaluation is many runs scored the same way. `examples/run_examples.py` runs the 12 tasks
and saves, for each, the tools called, failures, sources and verification problems. Here you write the scorer.
Simple, explainable checks (did it call `get_exchange_rate`? does the answer contain a number and `[S1]`?) catch
most regressions; use an LLM judge only for what rules cannot check.

## Task
In `starter.py`:
1. `score_run(run, expectation)`. `run` has `answer` (str), `tools` (list of tool names called), `seconds`, `error`.
   `expectation` has `tools` (names that must be called), optional `contains` (strings that must appear,
   case-insensitive), optional `forbidden` (regexes that must not match) and optional `max_seconds`.
   Return a dict: `tool_recall` (share of expected tools called, 1.0 if none expected), `contains_ok`,
   `forbidden_ok`, `fast_enough`, `cited` (answer has `[S<number>]`) and `passed` (no error, tool_recall == 1,
   contains_ok, forbidden_ok, fast_enough).
2. `summarize(scores)`: return `{"n", "pass_rate", "mean_tool_recall", "citation_rate"}`, rates rounded to 2 decimals.
3. `compare(a, b)`: given two summaries, return the name of the better one (`"a"`, `"b"`) by pass rate, then mean
   tool recall; `"tie"` if both are equal.

## Hints
- `re.search(r"\[S\d+\]", answer)` for citations.
- Try it on real data: load `outputs/examples/<timestamp>.json` from `examples/run_examples.py`.
