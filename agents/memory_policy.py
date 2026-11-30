"""v2's memory policy over the supplied store: what may be written, with which confidence, and what recall shows.

Writes come only after verification: the builder checks every evidence ref was received before calling `remember`
or `correct`, and says whether only player reports supplied them (`claim`). Confidence follows the source: a claim
0.3, else a case note 0.7 (the agent's conclusion) and anything else 0.9 (tool evidence). Identifiers and linkages
are valid 14 days. Every record belongs to team `gm-trust`, and recall shows only that team's records written by now,
still valid and active, each with its origin and age; anything under 0.5 is labelled unverified. A correction
supersedes the record it corrects.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from agents.storage.memory import MemoryStore
from starwake.world.clock import SimClock

TEAM = "gm-trust"
AUTHOR = "gm-assistant"
CONFIDENCE = {"tool": 0.9, "agent": 0.7, "user": 0.3}  # Meridian's `user` source is a player here
EXPIRING_KINDS = {"identifier": 14, "linkage": 14}  # days valid
KINDS = (*EXPIRING_KINDS, "case_note")
UNVERIFIED_BELOW = 0.5
FORMAT = "%Y-%m-%d %H:%M"


@dataclass
class MemoryPolicy:
    store: MemoryStore
    clock: SimClock

    def recall(self, tick: int, subject: str | None = None, text: str | None = None) -> dict[str, Any]:
        now = self.clock.timestamp(tick)
        found = self.store.search(team=TEAM, subject=subject, text=text, now=now)
        return {"memories": [self._shown(record, tick) for record in found]}

    def remember(
        self, tick: int, kind: str, subject: str, content: str, evidence_refs: list[str], run_ref: str, *, claim: bool
    ) -> dict[str, Any]:
        if kind not in KINDS:
            return {"error": f"kind must be one of {list(KINDS)}"}
        source = source_of(kind, claim)
        record = self.store.add(
            kind=kind,
            subject=subject,
            content=content,
            source_type=source,
            source_ref=f"{run_ref}: {', '.join(evidence_refs)}",
            author=AUTHOR,
            team=TEAM,
            created_at=self.clock.timestamp(tick),
            valid_until=self._valid_until(kind, tick),
            confidence=CONFIDENCE[source],
        )
        return {"memory_id": record.memory_id, "confidence": record.confidence, "valid_until": record.valid_until}

    def correct(
        self, tick: int, memory_id: str, content: str, evidence_refs: list[str], run_ref: str, *, claim: bool
    ) -> dict[str, Any]:
        """Supersede one active gm-trust record with a corrected one of the same kind and subject."""
        try:
            old = self.store.get(memory_id)
        except KeyError:
            return {"error": f"Unknown memory: {memory_id}"}
        if old.team != TEAM or old.status != "active":
            return {"error": f"{memory_id} is not an active {TEAM} memory"}
        source = source_of(old.kind, claim)
        record = self.store.add(
            kind=old.kind,
            subject=old.subject,
            content=content,
            source_type=source,
            source_ref=f"{run_ref}: {', '.join(evidence_refs)}",
            author=AUTHOR,
            team=TEAM,
            created_at=self.clock.timestamp(tick),
            valid_until=self._valid_until(old.kind, tick),
            confidence=CONFIDENCE[source],
            supersedes=memory_id,
        )
        return {"memory_id": record.memory_id, "supersedes": memory_id, "confidence": record.confidence}

    def _valid_until(self, kind: str, tick: int) -> str | None:
        days = EXPIRING_KINDS.get(kind)
        return None if days is None else (self.clock.at(tick) + timedelta(days=days)).strftime(FORMAT)

    def _shown(self, record: Any, tick: int) -> dict[str, Any]:
        age = self.clock.at(tick) - datetime.strptime(record.created_at, FORMAT)
        shown = {
            "memory_id": record.memory_id,
            "kind": record.kind,
            "subject": record.subject,
            "content": record.content,
            "origin": f"{record.source_type} ({record.source_ref}), written by {record.author}",
            "age_days": round(age.total_seconds() / 86400, 1),
            "confidence": record.confidence,
        }
        if record.supersedes:
            shown["corrects"] = record.supersedes
        if record.confidence < UNVERIFIED_BELOW:
            shown["label"] = "unverified"
        return shown


def source_of(kind: str, claim: bool) -> str:
    """A player's claim when only reports back it; an agent's conclusion for a case note; otherwise tool evidence."""
    if claim:
        return "user"
    return "agent" if kind == "case_note" else "tool"
