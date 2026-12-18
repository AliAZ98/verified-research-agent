# 05 · A research agent that does not invent papers

## Learning objectives
- Format references only from retrieved metadata.
- Check an answer's citations against the sources a run really collected.
- Label evidence: `[paper]`, `[code]`, `[interp]` (your interpretation) and `[unverified]`.

## Concept
LLMs produce plausible but non-existent titles and DOIs. The project's defence is structural: tools give each source
an id (`[S1]`); the research prompt requires citing those ids; `core/verification.py` rejects answers that cite
unknown ids or contain links and DOIs no tool returned. BibTeX comes from doi.org, never from the model.

## Task
In `starter.py`:
1. `format_reference(paper)`: from a dict with `authors` (list), `year`, `title`, `venue`, optional `doi`, return
   `"Isensee F, Jaeger PF, et al. (2021). nnU-Net: .... Nature Methods. https://doi.org/10...."`: at most two
   authors then `et al.`, and the DOI link only when present. Raise `ValueError` if the title or year is missing:
   never fill in a guess.
2. `check_answer(answer, sources)`: `sources` maps ids (`"S1"`) to URLs. Return a dict with
   `unknown_ids` (cited but not in `sources`), `unsupported_dois` (DOIs in the answer that appear in no source URL),
   and `uncited` (True if the answer cites nothing).
3. `label_claims(sentences, cited_kinds)`: for each sentence, return the label `[paper]` if it cites a source whose
   kind is `paper`, `[code]` for kind `repo`, `[unverified]` if it cites only `snippet` sources, else `[interp]`.

## Hints
- Citation pattern: `\[(S\d+)\]`; DOI pattern: `10\.\d{4,9}/[^\s\]\),;]+`.
- Compare DOIs case-insensitively.
- Look at `prompts/research_prompt.yaml` to see how the agent is told to use these labels.
