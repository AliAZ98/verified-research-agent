"""Exercise 01, reference solution."""

from smolagents import tool

ALLOWED_BYTES = (0.5, 1.0, 2.0, 4.0)


@tool
def gpu_memory_needed(params_billion: float, bytes_per_param: float = 2.0) -> str:
    """Estimates the GPU memory that a model's weights need (a lower bound: activations come on top).

    Args:
        params_billion: Number of parameters in billions, e.g. 7 for a 7B model.
        bytes_per_param: Bytes per parameter: 4 (fp32), 2 (fp16/bf16), 1 (int8) or 0.5 (4-bit).
    """
    if params_billion <= 0:
        raise ValueError("params_billion must be positive, e.g. 7 for a 7B model.")
    if float(bytes_per_param) not in ALLOWED_BYTES:
        raise ValueError(f"bytes_per_param must be one of {ALLOWED_BYTES}.")
    gb = params_billion * bytes_per_param
    return (f"{float(params_billion)}B parameters at {float(bytes_per_param)} bytes each need about {gb:.1f} GB "
            f"for the weights alone.")
