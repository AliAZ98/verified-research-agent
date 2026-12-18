"""Exercise 01: write your first smolagents tool. See README.md."""

from smolagents import tool  # noqa: F401  (you will need it)

ALLOWED_BYTES = (0.5, 1.0, 2.0, 4.0)


# TODO 1: decorate with @tool
def gpu_memory_needed(params_billion: float, bytes_per_param: float = 2.0) -> str:
    """TODO 2: one-line description of what the tool does.

    Args:
        params_billion: TODO
        bytes_per_param: TODO
    """
    # TODO 3: validate the input (raise ValueError with a helpful message)
    # TODO 4: compute the size in GB and return the sentence from the README
    raise NotImplementedError
