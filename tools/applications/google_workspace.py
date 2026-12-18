"""Gmail, Google Calendar, Drive, Docs and Sheets through the official Google API client.

All tools stay unavailable until `python main.py --google-login` has saved a token (see tools/applications/_google.py).
Read tools are low risk. Write tools (send email, create event) are `writes_external`, so:
- they are refused while permissions.yaml -> applications.read_only is true (the default), and
- when allowed, every call waits for a person's approval (CLI prompt or the UI's Pending actions panel).

Alternative: the community Google Workspace MCP server (taylorwilsdon/google_workspace_mcp), configured in
config/mcp_servers.yaml. Reference for scopes and structure: agno tools/google/*.
These tools are implemented against the documented Google APIs but were NOT tested here (no credentials).
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from email.mime.text import MIMEText

from core.exceptions import ToolError
from core.observation import ToolResult, cite
from core.tool_registry import agent_tool
from tools._util import clamp, cut
from tools.applications._google import GOOGLE_DEPS, google_ready, service


def _ready() -> tuple[bool, str]:
    return (True, "") if google_ready() else (False, "Google not connected (python main.py --google-login)")


COMMON = dict(category="applications", requires_network=True, dependencies=GOOGLE_DEPS, ready_check=_ready,
              reference="Google API docs; agno tools/google; taylorwilsdon/google_workspace_mcp")


@agent_tool(provider="gmail", tags=["email", "gmail", "inbox", "search", "mail"], untrusted_output=True, **COMMON)
def gmail_search(query: str, max_results: int = 10) -> str:
    """Searches your Gmail and returns sender, subject, date and snippet of matching messages (read-only).

    Args:
        query: Gmail search syntax, e.g. 'from:advisor@university.edu newer_than:7d' or 'subject:review is:unread'.
        max_results: Number of messages, 1 to 50.
    """
    gm = service("gmail", "v1")
    ids = gm.users().messages().list(userId="me", q=query, maxResults=clamp(max_results, 1, 50)).execute()
    lines = []
    for m in ids.get("messages", []):
        msg = gm.users().messages().get(userId="me", id=m["id"], format="metadata",
                                        metadataHeaders=["From", "Subject", "Date"]).execute()
        h = {x["name"]: x["value"] for x in msg["payload"].get("headers", [])}
        url = f"https://mail.google.com/mail/u/0/#all/{m['id']}"
        sid = cite(url, h.get("Subject", "(no subject)"), "api", "gmail", h.get("Date"), "gmail_search")
        lines.append(f"[{sid}] {h.get('Date', '')[:31]} — {h.get('From', '')}\n    {h.get('Subject', '')}\n"
                     f"    {msg.get('snippet', '')[:200]}  (id {m['id']})")
    return "\n".join(lines) or f"No messages match '{query}'."


@agent_tool(provider="gmail", tags=["email", "gmail", "read", "message"], untrusted_output=True, **COMMON)
def gmail_read_message(message_id: str) -> str:
    """Reads the full text of one Gmail message (read-only).

    Args:
        message_id: The id shown by gmail_search.
    """
    msg = service("gmail", "v1").users().messages().get(userId="me", id=message_id, format="full").execute()
    h = {x["name"]: x["value"] for x in msg["payload"].get("headers", [])}

    def body(part):
        if part.get("mimeType") == "text/plain" and part.get("body", {}).get("data"):
            return base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", "ignore")
        return "".join(body(p) for p in part.get("parts", []))

    return cut(f"From: {h.get('From')}\nTo: {h.get('To')}\nDate: {h.get('Date')}\nSubject: {h.get('Subject')}\n\n"
               f"{body(msg['payload']) or msg.get('snippet', '')}", 10000)


@agent_tool(provider="gmail", tags=["email", "send", "gmail", "write"], writes_external=True, risk_level="high",
            **COMMON)
def gmail_send_email(to: str, subject: str, body: str) -> str:
    """Sends an email from your Gmail account. ALWAYS waits for your explicit approval before sending.

    Args:
        to: Recipient address(es), comma-separated.
        subject: Subject line.
        body: Plain-text body.
    """
    msg = MIMEText(body)
    msg["to"], msg["subject"] = to, subject
    raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
    sent = service("gmail", "v1").users().messages().send(userId="me", body={"raw": raw}).execute()
    return f"Email sent to {to} (id {sent.get('id')})."


@agent_tool(provider="google calendar", tags=["calendar", "events", "meetings", "schedule", "agenda"], **COMMON)
def calendar_list_events(days_ahead: int = 7, max_results: int = 20) -> str:
    """Lists upcoming events in your primary Google Calendar (read-only).

    Args:
        days_ahead: How many days ahead to look, 1 to 90.
        max_results: Number of events, 1 to 100.
    """
    now = datetime.now(timezone.utc)
    events = service("calendar", "v3").events().list(
        calendarId="primary", timeMin=now.isoformat(), timeMax=(now + timedelta(days=clamp(days_ahead, 1, 90))).isoformat(),
        maxResults=clamp(max_results, 1, 100), singleEvents=True, orderBy="startTime").execute().get("items", [])
    lines = []
    for e in events:
        start = e["start"].get("dateTime", e["start"].get("date"))
        sid = cite(e.get("htmlLink", ""), e.get("summary", "(no title)"), "api", "google calendar", start,
                   "calendar_list_events")
        lines.append(f"[{sid}] {start} — {e.get('summary', '(no title)')} @ {e.get('location', '')}")
    return "\n".join(lines) or "No upcoming events."


@agent_tool(provider="google calendar", tags=["calendar", "event", "create", "meeting", "schedule"],
            writes_external=True, risk_level="high", **COMMON)
def calendar_create_event(title: str, start: str, end: str, description: str = "", location: str = "",
                          timezone_name: str = "Europe/Istanbul") -> str:
    """Creates an event in your primary Google Calendar. ALWAYS waits for your explicit approval.

    Args:
        title: Event title.
        start: Start as 'YYYY-MM-DDTHH:MM'.
        end: End as 'YYYY-MM-DDTHH:MM'.
        description: Optional description.
        location: Optional location.
        timezone_name: IANA time zone of start/end.
    """
    body = {"summary": title, "description": description, "location": location,
            "start": {"dateTime": start + (":00" if len(start) == 16 else ""), "timeZone": timezone_name},
            "end": {"dateTime": end + (":00" if len(end) == 16 else ""), "timeZone": timezone_name}}
    event = service("calendar", "v3").events().insert(calendarId="primary", body=body).execute()
    return f"Created '{title}': {event.get('htmlLink')}"


@agent_tool(provider="google drive", tags=["drive", "files", "documents", "search", "google docs"], **COMMON)
def drive_search_files(query: str, max_results: int = 10) -> str:
    """Searches your Google Drive by file name and content (read-only) and returns name, type, date and link.

    Args:
        query: Words to search for, e.g. 'thesis proposal'.
        max_results: Number of files, 1 to 50.
    """
    q = f"fullText contains '{query.replace(chr(39), ' ')}' and trashed = false"
    files = service("drive", "v3").files().list(q=q, pageSize=clamp(max_results, 1, 50),
                                                fields="files(id,name,mimeType,modifiedTime,webViewLink)").execute()
    lines = []
    for f in files.get("files", []):
        sid = cite(f["webViewLink"], f["name"], "api", "google drive", f.get("modifiedTime"), "drive_search_files")
        lines.append(f"[{sid}] {f['name']} ({f['mimeType'].rsplit('.', 1)[-1]}, modified {f['modifiedTime'][:10]}) "
                     f"id {f['id']}")
    return "\n".join(lines) or f"No Drive files match '{query}'."


@agent_tool(provider="google drive", tags=["drive", "google docs", "read", "document", "export"],
            untrusted_output=True, **COMMON)
def drive_read_document(file_id: str) -> str:
    """Reads a Google Doc (exported as plain text) or a text file from Drive (read-only).

    Args:
        file_id: The Drive file id from drive_search_files.
    """
    drive = service("drive", "v3")
    meta = drive.files().get(fileId=file_id, fields="name,mimeType,webViewLink").execute()
    if meta["mimeType"] == "application/vnd.google-apps.document":
        data = drive.files().export(fileId=file_id, mimeType="text/plain").execute()
    elif meta["mimeType"].startswith("text/"):
        data = drive.files().get_media(fileId=file_id).execute()
    else:
        raise ToolError(f"{meta['name']} is a {meta['mimeType']}; only Google Docs and text files are supported.")
    sid = cite(meta["webViewLink"], meta["name"], "read", "google drive", None, "drive_read_document")
    return ToolResult(f"[{sid}] {meta['name']}\n\n{cut(data.decode('utf-8', 'ignore'), 15000)}")


@agent_tool(provider="google sheets", tags=["sheets", "spreadsheet", "table", "read", "google"], **COMMON)
def sheets_read_range(spreadsheet_id: str, cell_range: str = "A1:Z100") -> str:
    """Reads cell values from a Google Sheet (read-only).

    Args:
        spreadsheet_id: The id in the sheet's URL (between /d/ and /edit).
        cell_range: A1 range, optionally with the sheet name, e.g. 'Results!A1:F50'.
    """
    values = service("sheets", "v4").spreadsheets().values().get(spreadsheetId=spreadsheet_id,
                                                                 range=cell_range).execute().get("values", [])
    url = f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}"
    sid = cite(url, f"Google Sheet {spreadsheet_id}", "api", "google sheets", None, "sheets_read_range")
    return f"[{sid}] {len(values)} rows from {cell_range}\n" + "\n".join(" | ".join(r) for r in values[:200])
