"""Permission policy: which files tools may touch, which tools may run, and which calls need a person's approval.

Three mechanisms, all configured in config/permissions.yaml:

1. Path guard. `safe_path(path, write=False)` resolves a path and raises PermissionDeniedError unless it lies inside
   an allowed read root (or write root, for writes) and does not match a blocked pattern such as `.env`.
2. Tool policy. `check_tool(spec)` refuses disabled tools, everything that writes in public mode, and
   application write tools while `applications.read_only` is true.
3. Confirmation. Tools that send, publish or change external data never run straight away. The first call stores the
   request and returns an approval id; only a person can approve it (CLI prompt or the UI's "Pending actions"
   panel). Text from web pages or documents cannot approve anything, because approval is not a tool.
"""

from __future__ import annotations

import fnmatch
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from config.settings import PROJECT_ROOT, get_settings
from core.exceptions import PermissionDeniedError


# ---- paths ---------------------------------------------------------------------------------------------------
def _roots(kind: str) -> list[Path]:
    settings = get_settings()
    fs = settings.permissions.get("filesystem", {})
    roots = []
    for entry in fs.get(kind, []):
        p = Path(entry).expanduser()
        roots.append((p if p.is_absolute() else PROJECT_ROOT / p).resolve())
    if settings.public_mode:  # visitors: the demo files, the docs and what they uploaded themselves; no writing
        if kind == "write_roots":
            return []
        return [settings.workspace_dir.resolve() / "demo", PROJECT_ROOT / "examples", PROJECT_ROOT / "docs"]
    if kind == "read_roots":
        roots += [settings.workspace_dir.resolve(), settings.outputs_dir.resolve()]
        roots += [Path(p).resolve() for p in settings.permissions.get("database", {}).get("allowed_databases", [])]
    else:
        roots += [settings.workspace_dir.resolve(), settings.outputs_dir.resolve()]
    return list(dict.fromkeys(roots))


def allowed_roots(write: bool = False) -> list[Path]:
    return _roots("write_roots" if write else "read_roots")


def safe_path(path: str | Path, write: bool = False) -> Path:
    """Return the absolute path if the policy allows it, else raise PermissionDeniedError.

    Relative paths are taken relative to the workspace folder, so the agent can write `notes.md`.
    """
    settings = get_settings()
    raw = Path(str(path).strip().strip('"').strip("'")).expanduser()
    roots = allowed_roots(write)
    if settings.public_mode:
        if write:
            raise PermissionDeniedError("Writing files is not available in public mode.")
        from core.observation import current_run

        roots = roots + [(settings.workspace_dir.parent / f).resolve() for f in current_run().files]
    if raw.is_absolute():
        resolved = raw.resolve()
    elif settings.public_mode and raw.parts and raw.parts[0] == settings.workspace_dir.name:
        resolved = (settings.workspace_dir.parent / raw).resolve()
    elif raw.parts and any(raw.parts[0] == root.name for root in roots):
        # 'outputs/report.md' or 'docs/x.md': a path that starts with an allowed folder's name means that folder
        resolved = next((root.parent / raw).resolve() for root in roots if raw.parts[0] == root.name)
    else:
        resolved = (settings.workspace_dir / raw).resolve()
    if not any(resolved == root or root in resolved.parents for root in roots):
        names = ", ".join(str(r) for r in roots)
        raise PermissionDeniedError(
            f"'{path}' is outside the folders this agent may {'write' if write else 'read'} ({names}). "
            "Copy the file into the workspace folder, or add its folder to permissions.yaml.")
    for pattern in settings.permissions.get("filesystem", {}).get("blocked_patterns", []):
        if any(fnmatch.fnmatch(part.lower(), pattern.lower()) for part in resolved.parts[-3:]):
            raise PermissionDeniedError(f"'{resolved.name}' matches the blocked pattern '{pattern}'.")
    return resolved


# ---- tool policy ---------------------------------------------------------------------------------------------
def check_tool(spec) -> None:
    """Raise PermissionDeniedError if the policy forbids running this tool now."""
    settings = get_settings()
    if not spec.enabled:
        raise PermissionDeniedError(f"The tool '{spec.name}' is disabled.")
    if settings.public_mode:
        if spec.risk_level == "high" or spec.writes_external:
            raise PermissionDeniedError(f"'{spec.name}' is not available in public mode.")
        if spec.category == "applications":
            raise PermissionDeniedError("Application tools are not available in public mode.")
        if spec.name == "run_python_sandboxed":
            raise PermissionDeniedError("Python execution is not available in public mode.")
        if spec.writes_local:
            raise PermissionDeniedError(f"'{spec.name}' writes files, which is not available in public mode.")
        if spec.name in settings.permissions.get("public_mode_blocked_tools", []):
            raise PermissionDeniedError(f"'{spec.name}' shows this computer's own data, so public mode refuses it.")
    if spec.name == "run_python_sandboxed" and not settings.permissions.get("execution", {}).get("allow_python_tool"):
        raise PermissionDeniedError("run_python_sandboxed is switched off in permissions.yaml.")
    if spec.writes_external and spec.category == "applications" and \
            settings.permissions.get("applications", {}).get("read_only", True):
        raise PermissionDeniedError(
            f"'{spec.name}' changes data in an external account, and applications.read_only is true in "
            "permissions.yaml.")


def needs_confirmation(spec) -> bool:
    conf = get_settings().permissions.get("confirmation", {})
    if spec.writes_external and conf.get("required_for_writes", True):
        return True
    return spec.risk_level in conf.get("required_for_risk", ["high"])


# ---- confirmation --------------------------------------------------------------------------------------------
@dataclass
class PendingAction:
    id: str
    tool_name: str
    arguments: dict
    summary: str
    run: Callable[[], Any]
    created: float = field(default_factory=time.time)
    status: str = "pending"  # pending | approved | rejected | expired | failed
    result: str = ""

    @property
    def details(self) -> str:
        """Everything the action will send or change, in full, for the person who decides."""
        return "\n".join([f"Request {self.id}: {self.tool_name}"] + [f"{k}: {v}" for k, v in self.arguments.items()])


class ConfirmationManager:
    """Holds tool calls that wait for a person's decision.

    `interactive_callback` (set by the CLI) asks right away in the terminal; without it, calls wait in `pending`
    until the UI approves or rejects them.
    """

    def __init__(self):
        self.pending: dict[str, PendingAction] = {}
        self.interactive_callback: Callable[[PendingAction], bool] | None = None
        self._lock = threading.Lock()

    def request(self, tool_name: str, arguments: dict, run: Callable[[], Any]) -> str:
        shown = ", ".join(f"{k}={str(v)!r}" for k, v in arguments.items())
        action = PendingAction(uuid.uuid4().hex[:8], tool_name, arguments, f"{tool_name}({shown})", run)
        if self.interactive_callback is not None:
            approved = self.interactive_callback(action)
            return self._finish(action, approved)
        with self._lock:
            self.pending[action.id] = action
        return (f"APPROVAL REQUIRED: '{tool_name}' was not run. A person must approve request {action.id} in the "
                f"'Pending actions' panel. Tell the user what you want to do and that it is waiting for approval; "
                f"do not call the tool again.")

    def _finish(self, action: PendingAction, approved: bool) -> str:
        if not approved:
            action.status = "rejected"
            return f"The user rejected {action.summary}. Do not try again; tell the user."
        try:
            action.result = str(action.run())
            action.status = "approved"
        except Exception as e:
            action.status, action.result = "failed", f"{type(e).__name__}: {e}"
        return action.result

    def decide(self, action_id: str, approve: bool) -> str:
        with self._lock:
            action = self.pending.pop(action_id, None)
        if action is None:
            return f"No pending request {action_id}."
        expire = get_settings().permissions.get("confirmation", {}).get("expire_seconds", 900)
        if time.time() - action.created > expire:
            action.status = "expired"
            return f"Request {action_id} expired; ask the agent again."
        return self._finish(action, approve)

    def list_pending(self) -> list[PendingAction]:
        return [a for a in self.pending.values() if a.status == "pending"]


confirmations = ConfirmationManager()
