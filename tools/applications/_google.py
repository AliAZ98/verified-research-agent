"""Google OAuth for the application tools (Gmail, Calendar, Drive, Docs, Sheets).

One-time setup (docs/security.md has the details):
1. In Google Cloud Console create an OAuth client of type "Desktop app" and download its JSON.
2. Save it as credentials/google_client_secret.json (the credentials folder is git-ignored), or set
   GOOGLE_CLIENT_SECRET_FILE to its path.
3. pip install google-api-python-client google-auth-oauthlib
4. Run `python main.py --google-login` once: a browser window asks for consent; the token is saved to
   credentials/google_token.json.

Scopes are requested per service and read-only by default; write scopes are added only when
permissions.yaml -> applications.read_only is false.
Pattern adapted from agno tools/google/auth (shared credentials, registered scopes).
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from config.settings import PROJECT_ROOT, get_settings
from core.exceptions import MissingCredentialsError, MissingDependencyError

CRED_DIR = PROJECT_ROOT / "credentials"
READ_SCOPES = {
    "gmail": ["https://www.googleapis.com/auth/gmail.readonly"],
    "calendar": ["https://www.googleapis.com/auth/calendar.readonly"],
    "drive": ["https://www.googleapis.com/auth/drive.readonly"],
    "docs": ["https://www.googleapis.com/auth/documents.readonly"],
    "sheets": ["https://www.googleapis.com/auth/spreadsheets.readonly"],
}
WRITE_SCOPES = {
    "gmail": ["https://www.googleapis.com/auth/gmail.send", "https://www.googleapis.com/auth/gmail.compose"],
    "calendar": ["https://www.googleapis.com/auth/calendar.events"],
}
GOOGLE_DEPS = ["googleapiclient", "google_auth_oauthlib"]


def client_secret_file() -> Path:
    return Path(os.environ.get("GOOGLE_CLIENT_SECRET_FILE") or CRED_DIR / "google_client_secret.json")


def token_file() -> Path:
    return CRED_DIR / "google_token.json"


def google_ready() -> bool:
    return token_file().is_file() and all(importlib.util.find_spec(d) for d in GOOGLE_DEPS)


def all_scopes() -> list[str]:
    scopes = [s for v in READ_SCOPES.values() for s in v]
    if not get_settings().permissions.get("applications", {}).get("read_only", True):
        scopes += [s for v in WRITE_SCOPES.values() for s in v]
    return scopes


def credentials():
    if not all(importlib.util.find_spec(d) for d in GOOGLE_DEPS):
        raise MissingDependencyError("pip install google-api-python-client google-auth-oauthlib")
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    if not token_file().is_file():
        raise MissingCredentialsError("Google is not connected. Run: python main.py --google-login")
    creds = Credentials.from_authorized_user_file(str(token_file()))
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_file().write_text(creds.to_json(), encoding="utf-8")
    return creds


def login() -> str:
    """Interactive OAuth consent in the browser (run from the CLI, never by the agent)."""
    if not all(importlib.util.find_spec(d) for d in GOOGLE_DEPS):
        raise MissingDependencyError("pip install google-api-python-client google-auth-oauthlib")
    from google_auth_oauthlib.flow import InstalledAppFlow

    if not client_secret_file().is_file():
        raise MissingCredentialsError(f"Put your OAuth client JSON at {client_secret_file()}")
    flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_file()), all_scopes())
    creds = flow.run_local_server(port=0)
    CRED_DIR.mkdir(exist_ok=True)
    token_file().write_text(creds.to_json(), encoding="utf-8")
    return f"Saved Google token with scopes: {', '.join(all_scopes())}"


def service(name: str, version: str):
    from googleapiclient.discovery import build

    return build(name, version, credentials=credentials(), cache_discovery=False)
