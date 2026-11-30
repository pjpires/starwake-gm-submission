"""Storage: the SQLite memory store and the run checkpoint."""

from __future__ import annotations

import sqlite3
from pathlib import Path


def connect(path: str | Path) -> sqlite3.Connection:
    """A connection whose rows read by column name as well as by position."""
    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    return connection
