# 06 · Dynamic tool selection

## Learning objectives
- Explain why an agent should see 3–10 tools, not 97.
- Score tools against a request with names, tags and descriptions, plus synonyms for everyday words.
- Combine "always" tools from a profile with scored tools under a budget.

## Concept
Every tool description goes into the prompt. With 101 tools a local 9B model loses track and picks wrong ones; with
the right 8 it does well. `core/tool_selector.py` scores tools (name match 3, tag 2, description 1), adds a profile's
`always` list, and gives the agent `find_tools`/`load_tool` in case it needs something else mid-run. Users say
"dollar" and "lira", tools say "currency": a small synonym table bridges that gap. `tests/test_selection.py` checks
the 12 example tasks.

## Task
In `starter.py`, implement `select_tools(task, catalog, always=(), k=5)`:
- `catalog` is a list of dicts `{"name", "tags": [...], "description"}`.
- Tokenise the task (lowercase words of length ≥ 3, without the words in `STOP`), and expand each word with
  `SYNONYMS` (e.g. `"lira"` also counts as `"currency"`).
- Score each tool: +3 for each task word in the tool name's words (split on `_`), +2 in its tags, +1 in its
  description words.
- Return the `always` names first (in their order), then the highest-scoring other tools (score > 0, ties by name)
  until there are `k` names in total.

## Hints
- `re.findall(r"[a-z0-9]+", ...)` and a `set` for each field.
- Build the expanded word list as `words + [SYNONYMS[w] for w in words if w in SYNONYMS]`.
- Compare your selector with the real one: `python main.py --select "1 dollar in lira" --profile general`.
