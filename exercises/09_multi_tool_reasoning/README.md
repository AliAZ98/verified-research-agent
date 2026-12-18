# 09 · Multi-tool reasoning

## Learning objectives
- See how a CodeAgent chains several tools inside one Python step, instead of one tool call per LLM turn.
- Build an agent from tools and a model, and test it with a scripted model (no LLM, fully repeatable).
- Read the agent's memory: steps, code, observations, final answer.

## Concept
A tool-calling agent needs one model turn per tool call. A **CodeAgent** writes code, so one step can call
`get_rate(...)`, compute with the result, and call `calculate(...)` again, all before the model sees an observation.
Fewer turns means fewer tokens and fewer chances to lose track. To test agent logic without an LLM, the project uses
`ScriptedModel` (`tests/fakes.py`), which returns prepared replies in the `Thought: ... <code> ... </code>` format.

## Task
In `starter.py`:
1. Write two tools with `@tool`: `get_rate(base: str, target: str) -> float`, which returns a rate from the fixed
   table `RATES` (raise `ValueError` for unknown pairs), and `gpu_hours_cost(hours: float, price_per_hour_usd: float)
   -> float`.
2. `build_agent(model)`: return a `CodeAgent` with these two tools, `max_steps=4`, `verbosity_level=0`.
3. `solve_with_one_step()`: return the Python code (a string) that a perfect agent would write to answer *"How much
   does 120 GPU hours at $0.40/h cost in Turkish lira?"* in **one** step, ending with `final_answer(...)` of the
   number rounded to 2 decimals.

The test runs your agent with a `ScriptedModel` that replies with your code, then checks the answer and that only one
step was needed.

## Hints
- `from smolagents import CodeAgent, tool`.
- In the agent's code, tools are plain functions: `cost = gpu_hours_cost(hours=120, price_per_hour_usd=0.40)`.
- `agent.memory.steps` lists the steps; `agent.run(task)` returns the final answer.
