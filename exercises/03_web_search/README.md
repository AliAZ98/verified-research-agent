# 03 · Web search with fallbacks

## Learning objectives
- Build a search function that survives a provider outage by trying the next provider.
- Remove duplicate results and unwanted domains.
- Keep the difference between a *snippet* (what a search engine says about a page) and a page you actually read.

## Concept
Free search back-ends break without warning. `tools/internet/search.py` tries DDGS, then SearXNG, Tavily and
Firecrawl, and tells the agent which one answered and why the others failed. Results are deduplicated by normalised
URL (`https://a.com/x/` and `https://a.com/x#top` are the same page). Search results are cited with kind `snippet`,
which the verifier treats as *unverified* until a page is opened with `extract_webpage_content`.

## Task
In `starter.py`:
1. `normalize_url(url)`: lowercase scheme and host, drop `www.`, the `#fragment` and a trailing `/`.
2. `filter_results(results, exclude_domains)`: drop duplicates (by normalised URL) and results whose domain is in
   `exclude_domains` or a subdomain of one. Keep the original order.
3. `search_with_fallback(query, providers)`: `providers` is a list of `(name, function)`; call each in turn. A
   function may raise or return `[]`. Return `(name_used, results, errors)` where `errors` lists `"name: message"`
   for each provider that failed. If all fail, return `("", [], errors)`.

## Expected behaviour
```python
>>> search_with_fallback("q", [("down", broken), ("ok", lambda q: [{"url": "https://a.com", "title": "A"}])])
('ok', [{'url': 'https://a.com', 'title': 'A'}], ['down: timeout'])
```

## Hints
- `urllib.parse.urlsplit` gives you `scheme`, `netloc`, `path`, `query`.
- A domain `d` matches an excluded `x` when `d == x or d.endswith("." + x)`.
- Catch `Exception` per provider, never around the whole loop.
