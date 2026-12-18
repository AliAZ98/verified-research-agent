import pytest
from smolagents import Tool


def test_is_a_smolagents_tool_with_a_schema(target):
    t = target.gpu_memory_needed
    assert isinstance(t, Tool)
    assert t.name == "gpu_memory_needed"
    assert len(t.description) > 20 and "TODO" not in t.description
    assert t.inputs["params_billion"]["type"] == "number"
    assert "TODO" not in t.inputs["params_billion"]["description"]
    assert t.output_type == "string"


@pytest.mark.parametrize("params,bytes_,gb", [(7, 2, "14.0"), (14, 0.5, "7.0"), (0.5, 4, "2.0")])
def test_values(target, params, bytes_, gb):
    assert f"{gb} GB" in target.gpu_memory_needed(params_billion=params, bytes_per_param=bytes_)


@pytest.mark.parametrize("kwargs", [{"params_billion": 0}, {"params_billion": 7, "bytes_per_param": 3}])
def test_invalid_input(target, kwargs):
    with pytest.raises(ValueError):
        target.gpu_memory_needed(**kwargs)
