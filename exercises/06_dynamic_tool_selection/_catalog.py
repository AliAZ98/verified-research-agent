"""A small tool catalog shared by the starter, the solution and the tests."""

CATALOG = [
    {"name": "get_current_weather", "tags": ["weather", "temperature"], "description": "Current weather for a city."},
    {"name": "get_exchange_rate", "tags": ["currency", "exchange"], "description": "Converts money between currencies."},
    {"name": "search_arxiv", "tags": ["papers", "arxiv"], "description": "Searches arXiv preprints."},
    {"name": "search_github_repositories", "tags": ["github", "code"], "description": "Finds code repositories."},
    {"name": "inspect_gpu", "tags": ["gpu", "cuda", "memory"], "description": "Shows GPU memory and utilisation."},
    {"name": "read_pdf", "tags": ["pdf", "document"], "description": "Reads text from a PDF file."},
    {"name": "calculate", "tags": ["math"], "description": "Evaluates an arithmetic expression."},
    {"name": "get_current_datetime", "tags": ["time", "date"], "description": "Current date and time in a zone."},
]
STOP = {"the", "what", "and", "for", "with", "how", "much", "right", "now", "find", "about", "some", "today"}
SYNONYMS = {"lira": "currency", "dollar": "currency", "euro": "currency", "rain": "weather", "sunny": "weather",
            "paper": "papers", "preprint": "papers", "repo": "github", "vram": "gpu", "implementation": "code"}
