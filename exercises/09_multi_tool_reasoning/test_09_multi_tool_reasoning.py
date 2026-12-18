from fakes import ScriptedModel, code
from smolagents.memory import ActionStep


def test_agent_chains_tools_in_one_step(target):
    model = ScriptedModel([code(target.solve_with_one_step(), "Compute the cost, convert it, answer.")])
    agent = target.build_agent(model)
    answer = agent.run("How much does 120 GPU hours at $0.40/h cost in Turkish lira?")
    assert float(answer) == 2462.4
    steps = [s for s in agent.memory.steps if isinstance(s, ActionStep)]
    assert len(steps) == 1 and len(model.calls) == 1


def test_tool_errors_are_observations_not_crashes(target):
    model = ScriptedModel([code("get_rate(base='USD', target='XYZ')", "try an unknown pair"),
                           code("final_answer('no rate for XYZ')", "report it")])
    agent = target.build_agent(model)
    assert agent.run("rate USD to XYZ?") == "no rate for XYZ"
    steps = [s for s in agent.memory.steps if isinstance(s, ActionStep)]
    assert steps[0].error is not None and "XYZ" in str(steps[0].error)
