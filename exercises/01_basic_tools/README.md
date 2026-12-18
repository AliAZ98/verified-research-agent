# 01 · Basic tools

## Learning objectives
- Understand what an LLM sees when you give it a tool: a name, a description, typed inputs and an output type.
- Write a smolagents tool with `@tool`, type hints and an `Args:` docstring.
- Validate input and fail with a message the model can act on.

## Concept
A CodeAgent never reads your function body. It reads the **schema** that smolagents builds from the signature and
docstring, then writes Python like `gpu_memory_needed(params_billion=7, bytes_per_param=2)`. If the description is
vague, the model calls the tool wrongly or not at all. If an argument has no type, smolagents refuses to build the
tool. Good tools are narrow, well named, and return short text that already answers the question.

A model's weights take about `parameters × bytes per parameter`: 2 bytes for fp16/bf16, 1 for int8 and 0.5 for 4-bit.
That is a lower bound: activations, the KV cache and optimizer state come on top.

## Task
In `starter.py`, finish `gpu_memory_needed(params_billion: float, bytes_per_param: float = 2.0) -> str`:
1. Decorate it with `@tool` from smolagents.
2. Write a one-line description and an `Args:` section for both arguments.
3. Raise `ValueError` if `params_billion <= 0` or `bytes_per_param` is not one of 0.5, 1, 2 or 4.
4. Return text like `7.0B parameters at 2.0 bytes each need about 14.0 GB for the weights alone.`

## Expected behaviour
```python
>>> gpu_memory_needed(params_billion=7)
'7.0B parameters at 2.0 bytes each need about 14.0 GB for the weights alone.'
>>> gpu_memory_needed.inputs["params_billion"]["type"]
'number'
```

## Run the tests
```powershell
$env:EXERCISE_TARGET = "starter"; .venv\Scripts\python -m pytest exercises\01_basic_tools -q
```

## Hints
- `from smolagents import tool`
- The docstring format smolagents expects is the Google style: `Args:` with `name: description` lines.
- 1 billion parameters × 1 byte = 1 GB (10^9 bytes). Round to one decimal.
- Then register it the project way: compare with `tools/custom/example_tool.py`, which uses `@agent_tool`.
