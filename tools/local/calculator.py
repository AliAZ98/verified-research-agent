"""A safe calculator: evaluates math expressions by walking Python's syntax tree, never with eval().
Reference: agno calculator.py (one tool per operation); here one expression tool is easier for a CodeAgent."""

from __future__ import annotations

import ast
import math
import operator
import statistics

from core.exceptions import ToolError
from core.tool_registry import agent_tool

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.UAdd: operator.pos}
_FUNCS = {name: getattr(math, name) for name in ("sqrt", "exp", "log", "log10", "log2", "sin", "cos", "tan", "asin",
                                                  "acos", "atan", "atan2", "sinh", "cosh", "tanh", "floor", "ceil",
                                                  "factorial", "comb", "perm", "gcd", "lcm", "degrees", "radians",
                                                  "hypot", "isqrt")}
_FUNCS.update({"abs": abs, "round": round, "min": min, "max": max, "sum": sum, "mean": statistics.mean,
               "median": statistics.median, "stdev": statistics.stdev, "pstdev": statistics.pstdev})
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf}


def safe_eval(expression: str) -> float:
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10000:
                raise ToolError("Exponent too large.")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [ev(e) for e in node.elts]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ToolError(f"Not allowed in a calculation: {ast.dump(node)[:80]}")

    try:
        return ev(ast.parse(expression.replace("^", "**").replace("×", "*"), mode="eval"))
    except SyntaxError as e:
        raise ToolError(f"'{expression}' is not a valid expression: {e.msg}") from e
    except (ZeroDivisionError, OverflowError, ValueError) as e:
        raise ToolError(f"Math error: {e}") from e


@agent_tool(category="local", provider="python ast", tags=["math", "calculate", "arithmetic", "compute"])
def calculate(expression: str) -> str:
    """Evaluates a math expression exactly and safely, e.g. '(3.5e9 * 2) / 1024**3' or 'sqrt(2) * pi'.
    Supports + - * / // % ** (or ^), parentheses, pi, e, and sqrt, exp, log, log10, log2, sin, cos, tan, floor, ceil,
    factorial, comb, abs, round, min, max, sum, mean, median, stdev.

    Args:
        expression: The expression to evaluate.
    """
    result = safe_eval(expression)
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        result = int(result)
    return f"{expression} = {result}"
