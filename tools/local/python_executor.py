"""Run Python in a separate, time-limited process (`run_python_sandboxed`).

The CodeAgent already runs its own code in smolagents' LocalPythonExecutor, which only allows whitelisted imports.
This tool is for code that needs more (NumPy, pandas, matplotlib, your own scripts) without giving the agent's own
process those powers:

- a separate `python -I` process (isolated mode: ignores PYTHON* env vars and the user site-packages)
- working directory workspace/sandbox, a time limit (tools.yaml -> local.python_timeout_seconds)
- environment variables that look like secrets are removed from the child process
- output truncated; off by default (permissions.yaml -> execution.allow_python_tool) and always off in public mode

This is process isolation, not a security sandbox: the code can still read files and use the network with your user
rights. For untrusted code use a Docker or E2B executor (agents.yaml -> executor.type, docs/security.md).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

from config.settings import get_settings
from core.tool_registry import agent_tool
from tools._util import cut

def _switched_on() -> tuple[bool, str]:
    on = bool(get_settings().permissions.get("execution", {}).get("allow_python_tool"))
    return on, "switched off (see execution.allow_python_tool in permissions.yaml)"


_SECRET = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PAT|CREDENTIAL)", re.I)


@agent_tool(category="local", provider="subprocess", tags=["python", "code", "run", "numpy", "pandas", "script",
            "compute"], risk_level="medium", writes_local=True, ready_check=_switched_on)
def run_python_sandboxed(code: str, timeout_seconds: int = 0) -> str:
    """Runs Python code in a separate process (working folder workspace/sandbox) and returns stdout, stderr and the
    exit code. Use it for NumPy/pandas/matplotlib work your own code cannot import. Save files to the current folder.

    Args:
        code: The complete Python program to run. Print the results you need.
        timeout_seconds: Time limit in seconds (0 = the configured default, at most 300).
    """
    settings = get_settings()
    default = int(settings.tools.get("local", {}).get("python_timeout_seconds", 30))
    limit = min(int(timeout_seconds) or default, 300)
    folder = settings.workspace_dir / "sandbox"
    folder.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not _SECRET.search(k)}
    env.update({"PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"})
    with tempfile.NamedTemporaryFile("w", suffix=".py", dir=folder, delete=False, encoding="utf-8") as f:
        f.write(code)
        script = f.name
    try:
        done = subprocess.run([sys.executable, "-I", script], cwd=folder, env=env, capture_output=True, text=True,
                              timeout=limit, encoding="utf-8", errors="replace")
        out = f"exit code {done.returncode}\n--- stdout ---\n{cut(done.stdout, 8000) or '(empty)'}"
        if done.stderr.strip():
            out += f"\n--- stderr ---\n{cut(done.stderr, 4000)}"
        return out
    except subprocess.TimeoutExpired:
        return f"Stopped: the code ran longer than {limit} seconds."
    finally:
        os.unlink(script)
