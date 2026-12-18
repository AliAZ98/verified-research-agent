"""TOOL TEMPLATE: copy this file to tools/custom/my_tool.py and edit it. It is discovered automatically.

Checklist for a good tool (the model only sees the name, the docstring and the argument types):
1. A clear verb_noun name: what it does, not how (`get_exchange_rate`, not `frankfurter_call`).
2. A first docstring paragraph that says what it returns and when to use it.
3. An `Args:` section with one line per argument (smolagents refuses tools without it), with an example value.
4. Type hints on every argument and `-> str` as return type (a CodeAgent prints and reads text best).
5. Validate inputs early and raise ToolError with a message that tells the agent what to do instead.
6. Use core.http for network calls (timeouts, retries, caching) and cite() for every source you return.
7. Import heavy optional packages inside the function and list them in `dependencies`, so a missing package only
   disables this tool, not the whole project.
8. A unit test in tests/ (see tests/test_custom_tool.py) and a usage example in the docstring or README.

Usage example:
    >>> from tools.custom.example_tool import example_word_stats
    >>> print(example_word_stats(text="Agents call tools. Tools return observations."))
"""

from __future__ import annotations

import collections
import logging
import re

from core.exceptions import ToolError
from core.tool_registry import agent_tool

log = logging.getLogger("agent.tools.custom")


@agent_tool(
    category="local",          # internet | research | local | applications
    provider="python",         # the service or library behind it
    tags=["text", "words", "statistics", "example"],  # words the keyword selector should match
    requires_network=False,    # True for anything that calls the internet
    api_key_env=[],            # environment variables that MUST exist (else the tool is marked unavailable)
    dependencies=[],           # Python modules that must be importable
    risk_level="low",          # low | medium | high (high needs a person's approval for each call)
    writes_local=False, writes_external=False,
)
def example_word_stats(text: str, top_n: int = 5) -> str:
    """Counts words and sentences in a text and lists the most frequent words. A minimal example tool.

    Args:
        text: The text to analyse.
        top_n: How many of the most frequent words to list, 1 to 50.
    """
    if not text.strip():
        raise ToolError("The text is empty.")
    if not 1 <= int(top_n) <= 50:
        raise ToolError("top_n must be between 1 and 50.")
    words = re.findall(r"[\w'-]+", text.lower())
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    common = collections.Counter(w for w in words if len(w) > 2).most_common(int(top_n))
    log.debug("counted %d words", len(words))
    return (f"{len(words)} words, {len(set(words))} distinct, {len(sentences)} sentences. "
            f"Most frequent: {', '.join(f'{w} ({n})' for w, n in common)}")
