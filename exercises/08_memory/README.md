# 08 · Memory

## Learning objectives
- Separate short-term memory (what goes into the next prompt) from long-term history (what is stored).
- Keep the prompt small with a sliding window and per-turn truncation.
- Never store secrets: redact before saving.

## Concept
A CodeAgent run already has its own step memory. Between requests the project keeps a `ConversationMemory` (the
last 6 turns, each cut to 2 500 characters, prepended to the next request) and a `MemoryStore` (SQLite: sessions,
messages, tool executions, facts) with retention. Both pass text through `redact()` from `core/logging_setup.py`.

## Task
In `starter.py`, implement `SlidingMemory(max_turns=4, max_chars=200)`:
- `add(role, text)`: store a turn, **redacted** with `redact()` below, cut to `max_chars` (add `"…"` when cut).
- `context(new_request)`: return the last `max_turns` turns as lines `"user: ..."` / `"assistant: ..."`, then a
  blank line, then `"Current request: <new_request>"`. With no turns, return only the request line.
- `remember(key, value)` / `recall(key)`: a small fact store (redacted as well); `recall` of an unknown key returns
  `None`.
And implement `redact(text)`: replace anything matching `sk-[A-Za-z0-9]{16,}`, `hf_[A-Za-z0-9]{16,}` or
`ghp_[A-Za-z0-9]{20,}` with `[REDACTED]`.

## Hints
- `collections.deque(maxlen=...)` is a ready-made sliding window, but storing everything and slicing `[-n:]` is fine.
- Compare with `core/memory.py` and `core/logging_setup.py`.
