"""Prompt files. Each YAML file has an `instructions` text and a short `description`.

The instructions are added to smolagents' own CodeAgent system prompt (through `CodeAgent(instructions=...)`), so the
library's description of tools and of the code format stays intact and only our rules are added on top.
"""

from functools import lru_cache

import yaml

from config.settings import PROMPTS_DIR


@lru_cache(maxsize=None)
def load_prompt(name: str) -> dict:
    path = PROMPTS_DIR / f"{name}.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
