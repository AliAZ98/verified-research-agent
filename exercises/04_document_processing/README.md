# 04 · Document processing

## Learning objectives
- Turn a long document into passages and pick the few that answer a question.
- Understand why agents should not paste a whole PDF into the context.
- Read the structure (headings) of a Markdown document converted by MarkItDown.

## Concept
A 20-page paper is about 15 000 tokens: more than many local models handle well alongside tools and history. The
project's `read_pdf` and `read_document` (MarkItDown) therefore accept `looking_for` and return only the best
passages (`tools/_util.py: split_passages, best_passages`). Scoring by overlapping words is crude but fast,
transparent and needs no model; embeddings are the next step up.

## Task
In `starter.py`:
1. `split_passages(text, max_chars=600)`: split on blank lines; merge consecutive short paragraphs until a passage
   would exceed `max_chars`; never return empty passages.
2. `best_passages(text, query, k=3, max_chars=600)`: split with `split_passages(text, max_chars)`, score each passage by how many distinct query words (lowercase, length ≥ 3) it
   contains; return the top `k` passages with a score > 0, **in document order**.
3. `outline(markdown)`: return the headings as a list of `(level, title)`, e.g. `[(1, "Title"), (2, "Method")]`.

## Hints
- `re.findall(r"[a-z0-9]+", text.lower())` gives you words.
- Sort `(score, index)` pairs, take `k`, then sort the chosen ones by index again.
- A heading line matches `^(#{1,6})\s+(.*)$`.
- Try it on a real paper: `python main.py --test-tool read_pdf --args "{\"path_or_url\": \"https://arxiv.org/pdf/1809.10486\", \"looking_for\": \"preprocessing\"}"`.
