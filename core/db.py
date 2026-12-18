"""SQLite connections that close themselves.

`with sqlite3.connect(...) as db:` only commits; the file stays open until garbage collection, which on Windows keeps
it locked. Connections made with `connect()` below commit (or roll back) *and* close at the end of the `with` block.
"""

from __future__ import annotations

import sqlite3


class ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc, tb):
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            self.close()


def connect(database, **kwargs) -> sqlite3.Connection:
    return sqlite3.connect(database, factory=ClosingConnection, **kwargs)
