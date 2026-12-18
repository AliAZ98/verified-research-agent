"""Read-only SQL tools.

SQLite databases are opened with `mode=ro` (the file cannot be changed) and an authorizer that refuses anything but
reading, so even a crafted query cannot write. PostgreSQL/MySQL work through SQLAlchemy when DATABASE_URL is set
(optional: pip install sqlalchemy psycopg[binary] or pymysql); those queries run in a read-only transaction where
the server supports it. Reference: agno sql.py, postgres.py, duckdb.py.
"""

from __future__ import annotations

import os
import re
import sqlite3

from core.db import connect as db_connect
from config.settings import get_settings
from core.exceptions import MissingCredentialsError, PermissionDeniedError, ToolError
from core.observation import ToolResult, cite
from core.permissions import safe_path
from core.tool_registry import agent_tool
from tools._util import clamp

_READ_ONLY = re.compile(r"^\s*(select|with|pragma|explain)\b", re.I)
_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_PRAGMA,
                    getattr(sqlite3, "SQLITE_RECURSIVE", 33)}


def check_read_only(sql: str) -> None:
    statements = [s for s in sql.strip().rstrip(";").split(";") if s.strip()]
    if len(statements) != 1 or not _READ_ONLY.match(statements[0]):
        raise PermissionDeniedError("Only a single SELECT / WITH / PRAGMA / EXPLAIN statement is allowed.")


_READ_PRAGMAS = {"table_info", "table_xinfo", "index_list", "index_info", "index_xinfo", "foreign_key_list",
                 "table_list", "database_list"}


def _authorizer(action, arg1, arg2, db_name, trigger):
    if action == sqlite3.SQLITE_PRAGMA:  # schema pragmas are reads; `PRAGMA x = y` on anything else is refused
        return sqlite3.SQLITE_OK if arg2 is None or arg1 in _READ_PRAGMAS else sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def connect_sqlite(path: str) -> sqlite3.Connection:
    file = safe_path(path)
    if not file.is_file():
        raise ToolError(f"{file} does not exist.")
    db = db_connect(f"{file.as_uri()}?mode=ro", uri=True, timeout=10)
    db.set_authorizer(_authorizer)
    return db


@agent_tool(category="local", provider="sqlite3", tags=["sql", "sqlite", "database", "schema", "tables"],
            requires_network=False)
def sqlite_schema(database_path: str) -> str:
    """Shows the tables of a SQLite database with their columns, types and row counts.

    Args:
        database_path: Path of the .sqlite/.db file inside the allowed folders.
    """
    with connect_sqlite(database_path) as db:
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE "
                                           "'sqlite_%' ORDER BY name")]
        lines = [f"{database_path}: {len(tables)} tables"]
        for t in tables:
            cols = db.execute(f'PRAGMA table_info("{t}")').fetchall()
            count = db.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            lines.append(f"- {t} ({count} rows): " + ", ".join(f"{c[1]} {c[2]}{' PK' if c[5] else ''}" for c in cols))
    return "\n".join(lines)


@agent_tool(category="local", provider="sqlite3", tags=["sql", "sqlite", "query", "select", "database"],
            requires_network=False)
def sqlite_query(database_path: str, sql: str, max_rows: int = 0) -> str:
    """Runs one read-only SQL query (SELECT/WITH/PRAGMA/EXPLAIN) on a SQLite database and returns the rows as a table.

    Args:
        database_path: Path of the .sqlite/.db file inside the allowed folders.
        sql: The SQL query.
        max_rows: Maximum rows to return (0 = the configured limit, 200 by default).
    """
    check_read_only(sql)
    limit = clamp(max_rows or get_settings().tools.get("local", {}).get("sql_row_limit", 200), 1, 5000)
    with connect_sqlite(database_path) as db:
        try:
            cur = db.execute(sql)
        except sqlite3.DatabaseError as e:
            raise ToolError(f"SQL error: {e}") from e
        columns = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(limit + 1)
    more = len(rows) > limit
    rows = rows[:limit]
    cite(safe_path(database_path).as_uri(), f"SQLite {database_path}", "local", "sqlite", None, "sqlite_query")
    header = " | ".join(columns)
    body = "\n".join(" | ".join(str(v) for v in r) for r in rows)
    return ToolResult(f"{len(rows)} rows{' (more not shown)' if more else ''}\n{header}\n{body}",
                      data={"columns": columns, "rows": rows})


@agent_tool(category="local", provider="sqlite3 + pandas", tags=["sql", "export", "csv", "database"],
            requires_network=False, writes_local=True, dependencies=["pandas"])
def export_query_to_csv(database_path: str, sql: str, output_name: str) -> str:
    """Runs a read-only SQL query on a SQLite database and saves all result rows to outputs/exports as CSV.

    Args:
        database_path: Path of the database inside the allowed folders.
        sql: A single read-only query.
        output_name: CSV file name, e.g. 'results.csv'.
    """
    import pandas as pd

    check_read_only(sql)
    with connect_sqlite(database_path) as db:
        df = pd.read_sql_query(sql, db)
    out = safe_path(get_settings().outputs_dir / "exports" / output_name, write=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return f"Saved {len(df)} rows x {len(df.columns)} columns to {out}"


@agent_tool(category="local", provider="sqlalchemy", tags=["sql", "postgres", "postgresql", "mysql", "database",
            "query"], dependencies=["sqlalchemy"], api_key_env=["DATABASE_URL"], requires_network=True)
def sql_database_query(sql: str, max_rows: int = 100) -> str:
    """Runs one read-only query on the PostgreSQL or MySQL database configured in DATABASE_URL.

    Args:
        sql: A single SELECT/WITH/EXPLAIN query.
        max_rows: Maximum rows to return, 1 to 2000.
    """
    from sqlalchemy import create_engine, text

    url = os.environ.get("DATABASE_URL")
    if not url:
        raise MissingCredentialsError("DATABASE_URL is not set.")
    check_read_only(sql)
    engine = create_engine(url, pool_pre_ping=True)
    with engine.connect() as conn:
        if engine.dialect.name == "postgresql":
            conn.execute(text("SET TRANSACTION READ ONLY"))
        elif engine.dialect.name == "mysql":
            conn.execute(text("SET SESSION TRANSACTION READ ONLY"))
        result = conn.execute(text(sql))
        columns = list(result.keys())
        rows = result.fetchmany(clamp(max_rows, 1, 2000))
    return " | ".join(columns) + "\n" + "\n".join(" | ".join(str(v) for v in r) for r in rows)
