"""v3's checkpoint: the run, its finished phases, its intents and its approvals, in SQLite at `runs/<id>/state.db`.

Every write commits before it returns, so a run stopped at any point leaves what it had finished. An intent is
written before its executor call and settled after it; one still `pending` on resume may or may not have reached the
world, so resume asks `action_status` rather than dispatching it again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.storage import connect
from starwake.world.model import canonical_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS run (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tasks (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    phase TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    status TEXT NOT NULL,
    tick INTEGER NOT NULL,
    result TEXT NOT NULL,
    UNIQUE (phase, attempt)
);
CREATE TABLE IF NOT EXISTS intents (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL UNIQUE,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    params TEXT NOT NULL,
    params_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    approval_ref TEXT,
    result TEXT
);
CREATE TABLE IF NOT EXISTS approvals (
    ref TEXT PRIMARY KEY,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    params_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    expires_tick INTEGER NOT NULL
);
"""

# An intent's status: written before dispatch, then what the executor said, or `unconfirmed` when it never answered.
# Resume settles pending and unconfirmed intents by `action_status`: confirmed, or `not_dispatched` to send again.
PENDING, CONFIRMED, FAILED, UNCONFIRMED = "pending", "confirmed", "failed", "unconfirmed"
NOT_DISPATCHED = "not_dispatched"


@dataclass(frozen=True)
class StoredIntent:
    key: str
    action: str
    target: str
    params: dict[str, Any]
    params_hash: str
    status: str
    approval_ref: str | None
    result: dict[str, Any] | None


class CheckpointStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = path
        self.db = connect(path)
        self.db.isolation_level = None  # autocommit: every write commits before it returns
        self.db.executescript(SCHEMA)

    # Run ---------------------------------------------------------------------------------------------

    def get(self, key: str) -> Any:
        row = self.db.execute("SELECT value FROM run WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: Any) -> None:
        self.db.execute("INSERT OR REPLACE INTO run VALUES (?, ?)", (key, json.dumps(value, sort_keys=True)))

    # Phases ------------------------------------------------------------------------------------------

    def finished(self, phase: str, attempt: int = 1) -> dict[str, Any] | None:
        """A finished phase's result, reused on resume rather than run again."""
        row = self.db.execute(
            "SELECT result FROM tasks WHERE phase = ? AND attempt = ? AND status = 'done'", (phase, attempt)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def finish(self, phase: str, result: dict[str, Any], tick: int, attempt: int = 1) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO tasks (phase, attempt, status, tick, result) VALUES (?, ?, 'done', ?, ?)",
            (phase, attempt, tick, json.dumps(result, sort_keys=True)),
        )

    def finished_tick(self, phase: str, attempt: int = 1) -> int | None:
        row = self.db.execute(
            "SELECT tick FROM tasks WHERE phase = ? AND attempt = ? AND status = 'done'", (phase, attempt)
        ).fetchone()
        return row[0] if row else None

    def phases(self) -> list[tuple[str, int]]:
        return [tuple(row) for row in self.db.execute("SELECT phase, attempt FROM tasks ORDER BY seq")]

    # Intents -----------------------------------------------------------------------------------------

    def intend(self, key: str, action: str, target: str, params: dict[str, Any], approval_ref: str | None) -> None:
        """Record an intent before its executor call; an intent already stored keeps its params and status."""
        self.db.execute(
            "INSERT OR IGNORE INTO intents (key, action, target, params, params_hash, status, approval_ref) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (key, action, target, json.dumps(params, sort_keys=True), canonical_hash(params), PENDING, approval_ref),
        )

    def settle(self, key: str, status: str, result: dict[str, Any] | None, approval_ref: str | None = None) -> None:
        self.db.execute(
            "UPDATE intents SET status = ?, result = ?, approval_ref = COALESCE(?, approval_ref) WHERE key = ?",
            (status, json.dumps(result, sort_keys=True, default=str), approval_ref, key),
        )

    def intent(self, key: str) -> StoredIntent | None:
        found = [i for i in self.intents() if i.key == key]
        return found[0] if found else None

    def intents(self, *statuses: str) -> list[StoredIntent]:
        rows = self.db.execute(
            "SELECT key, action, target, params, params_hash, status, approval_ref, result FROM intents ORDER BY seq"
        ).fetchall()
        intents = [
            StoredIntent(key, action, target, json.loads(params), digest, status, ref, json.loads(result or "null"))
            for key, action, target, params, digest, status, ref, result in rows
        ]
        return [i for i in intents if not statuses or i.status in statuses]

    # Approvals ---------------------------------------------------------------------------------------

    def approve(self, approval: dict[str, Any]) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO approvals VALUES (?, ?, ?, ?, ?, ?)",
            (
                approval["approval_ref"],
                approval["action"],
                approval["target"],
                approval["params_hash"],
                approval["status"],
                approval["expires_tick"],
            ),
        )

    def approval(self, action: str, target: str, params: dict[str, Any], tick: int) -> str | None:
        """An approved, unexpired approval for exactly this action, target and parameters."""
        row = self.db.execute(
            "SELECT ref FROM approvals WHERE action = ? AND target = ? AND params_hash = ? AND status = 'approved' "
            "AND expires_tick >= ? ORDER BY rowid DESC",
            (action, target, canonical_hash(params), tick),
        ).fetchone()
        return row[0] if row else None
