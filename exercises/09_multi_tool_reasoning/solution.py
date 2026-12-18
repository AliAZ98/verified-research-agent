"""Exercise 09, reference solution."""

from __future__ import annotations

from smolagents import CodeAgent, tool

RATES = {("USD", "TRY"): 51.3, ("USD", "EUR"): 0.93, ("EUR", "TRY"): 55.2}


@tool
def get_rate(base: str, target: str) -> float:
    """Returns the exchange rate from one currency to another (fixed demo table).

    Args:
        base: Currency to convert from, e.g. 'USD'.
        target: Currency to convert to, e.g. 'TRY'.
    """
    key = (base.upper(), target.upper())
    if key not in RATES:
        raise ValueError(f"No rate for {key[0]}->{key[1]}; known pairs: {list(RATES)}")
    return RATES[key]


@tool
def gpu_hours_cost(hours: float, price_per_hour_usd: float) -> float:
    """Computes the cost in USD of renting a GPU.

    Args:
        hours: Number of GPU hours.
        price_per_hour_usd: Price of one GPU hour in US dollars.
    """
    return hours * price_per_hour_usd


def build_agent(model):
    return CodeAgent(tools=[get_rate, gpu_hours_cost], model=model, max_steps=4, verbosity_level=0)


def solve_with_one_step() -> str:
    return ("usd = gpu_hours_cost(hours=120, price_per_hour_usd=0.40)\n"
            "rate = get_rate(base='USD', target='TRY')\n"
            "final_answer(round(usd * rate, 2))")
