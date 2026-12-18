"""Exercise 09: chaining tools in one CodeAgent step. See README.md."""

from __future__ import annotations

from smolagents import CodeAgent, tool  # noqa: F401

RATES = {("USD", "TRY"): 51.3, ("USD", "EUR"): 0.93, ("EUR", "TRY"): 55.2}


# TODO: @tool get_rate(base: str, target: str) -> float
# TODO: @tool gpu_hours_cost(hours: float, price_per_hour_usd: float) -> float


def build_agent(model):
    # TODO
    raise NotImplementedError


def solve_with_one_step() -> str:
    # TODO: return the code string
    raise NotImplementedError
