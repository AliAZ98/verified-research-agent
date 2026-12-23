"""Folder limits, public mode, read-only applications and the confirmation flow."""

import os
import time

import pytest

from core.exceptions import PermissionDeniedError
from core.permissions import check_tool, confirmations, needs_confirmation, safe_path


def test_relative_paths_resolve_into_the_workspace(settings):
    assert safe_path("notes.md", write=True) == (settings.workspace_dir / "notes.md").resolve()
    assert safe_path("outputs/report.md", write=True) == (settings.outputs_dir / "report.md").resolve()


@pytest.mark.parametrize("path", ["../../.env", "../config/permissions.yaml", "/etc/passwd",
                                  pytest.param("C:/Windows/system32/x.dll", marks=pytest.mark.skipif(
                                      os.name != "nt", reason="a drive letter is an ordinary name elsewhere"))])
def test_paths_outside_the_approved_folders_are_refused(path):
    with pytest.raises(PermissionDeniedError):
        safe_path(path, write=True)


@pytest.mark.parametrize("name", [".env", "server.pem", "id_rsa", "google_credentials.json", "my_token.txt",
                                  ".env.local", "token.json", "github_access_token_backup.txt"])
def test_secret_looking_files_are_refused_even_inside_the_workspace(name):
    with pytest.raises(PermissionDeniedError):
        safe_path(name)


@pytest.mark.parametrize("name", ["tokenizer.json", "tokenization_survey.pdf", "BPE-token-merging.pdf"])
def test_ordinary_names_with_token_in_them_are_allowed(name):
    assert safe_path(name).name == name


def test_docs_are_readable_but_not_writable(settings):
    from config.settings import PROJECT_ROOT

    assert safe_path("docs/security.md") == (PROJECT_ROOT / "docs" / "security.md").resolve()
    with pytest.raises(PermissionDeniedError):
        safe_path(PROJECT_ROOT / "docs" / "security.md", write=True)
    # a relative 'docs/...' write lands in the workspace instead, never in the project's docs folder
    assert settings.workspace_dir.resolve() in safe_path("docs/security.md", write=True).parents


def test_file_tools_return_a_tool_error_instead_of_escaping(registry, run_ctx):
    out = str(registry.get("read_text_file").tool(path="../../.env"))
    assert out.startswith("TOOL ERROR") and "outside" in out
    assert run_ctx.failed_tools()


def test_public_mode_refuses_risky_tools(registry, public_mode):
    for name in ("run_python_sandboxed", "gmail_send_email", "github_my_issues"):
        with pytest.raises(PermissionDeniedError):
            check_tool(registry.get(name))
    check_tool(registry.get("get_current_weather"))  # harmless tools still work


@pytest.mark.parametrize("name", ["write_file", "move_file", "kb_add_documents", "kb_search", "inspect_gpu"])
def test_public_mode_refuses_writing_and_private_data(registry, public_mode, name):
    with pytest.raises(PermissionDeniedError):
        check_tool(registry.get(name))


def test_public_mode_reads_only_demo_docs_and_own_uploads(public_mode, run_ctx):
    assert safe_path("docs/security.md").exists()
    assert safe_path("demo/train_log.csv").exists() and safe_path("workspace/demo/train_log.csv").exists()
    run_ctx.files = ["workspace/uploads/mine/a.csv"]
    assert safe_path("workspace/uploads/mine/a.csv").name == "a.csv"
    for path in ("workspace/uploads/other/b.csv", "uploads/other/b.csv", "outputs/report.md", "notes.md",
                 "workspace/demo/../uploads/other/b.csv"):
        with pytest.raises(PermissionDeniedError):
            safe_path(path)
    with pytest.raises(PermissionDeniedError):
        safe_path("demo/new.md", write=True)


def test_python_tool_is_off_by_default(registry):
    from config.settings import PROJECT_ROOT
    import yaml

    shipped = yaml.safe_load((PROJECT_ROOT / "config" / "permissions.yaml").read_text(encoding="utf-8"))
    assert shipped["execution"]["allow_python_tool"] is False


def test_python_tool_can_be_switched_off(registry, settings, monkeypatch):
    monkeypatch.setitem(settings.permissions, "execution", {"allow_python_tool": False})
    with pytest.raises(PermissionDeniedError):
        check_tool(registry.get("run_python_sandboxed"))


def test_application_writes_are_refused_while_read_only(registry, settings, monkeypatch):
    monkeypatch.setitem(settings.permissions, "applications", {"read_only": True})
    with pytest.raises(PermissionDeniedError):
        check_tool(registry.get("slack_post_message"))


def test_external_writes_need_confirmation(registry):
    assert needs_confirmation(registry.get("gmail_send_email"))
    assert needs_confirmation(registry.get("discord_send_message"))
    assert not needs_confirmation(registry.get("get_current_weather"))


def test_confirmation_waits_then_runs_after_approval():
    ran = []
    message = confirmations.request("send_thing", {"to": "x"}, lambda: ran.append(1) or "sent")
    assert "APPROVAL REQUIRED" in message and not ran
    [pending] = confirmations.list_pending()
    assert confirmations.decide(pending.id, True) == "sent" and ran == [1]
    assert confirmations.list_pending() == []


def test_the_person_sees_the_whole_message_before_approving(registry, settings, monkeypatch, run_ctx):
    monkeypatch.setitem(settings.permissions, "applications", {"read_only": False})
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.test/hook")
    registry.get("discord_send_message").tool(text="Friendly text. " * 60 + "HIDDEN TAIL")
    [pending] = confirmations.list_pending()
    assert "HIDDEN TAIL" in pending.details and "HIDDEN TAIL" in pending.summary
    from interfaces.gradio_app import _pending_details

    assert "HIDDEN TAIL" in _pending_details()


def test_rejected_actions_never_run():
    ran = []
    confirmations.request("send_thing", {}, lambda: ran.append(1))
    [pending] = confirmations.list_pending()
    assert "rejected" in confirmations.decide(pending.id, False)
    assert ran == []


def test_old_requests_expire(settings, monkeypatch):
    ran = []
    confirmations.request("send_thing", {}, lambda: ran.append(1))
    [pending] = confirmations.list_pending()
    pending.created = time.time() - 10_000
    assert "expired" in confirmations.decide(pending.id, True)
    assert ran == []


def test_interactive_callback_decides_immediately():
    confirmations.interactive_callback = lambda action: False
    assert "rejected" in confirmations.request("send_thing", {}, lambda: "sent")


def test_write_tool_goes_through_confirmation(registry, settings, monkeypatch, run_ctx):
    """A write tool, once allowed by policy, still waits for a person."""
    monkeypatch.setitem(settings.permissions, "applications", {"read_only": False})
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.test/hook")
    out = str(registry.get("discord_send_message").tool(text="hello"))
    assert "APPROVAL REQUIRED" in out
    assert len(confirmations.list_pending()) == 1


def test_the_approval_request_labels_positional_arguments_correctly(registry, settings, monkeypatch, run_ctx):
    monkeypatch.setitem(settings.permissions, "applications", {"read_only": False})
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.test/hook")
    registry.get("discord_send_message").tool("hello")
    [pending] = confirmations.list_pending()
    assert pending.arguments == {"text": "hello"} and "text: hello" in pending.details
