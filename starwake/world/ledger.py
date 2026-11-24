"""Transaction records and their allowed status transitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from starwake.world.resources import Resources

LEDGER_KINDS = ("transfer", "cancel", "rollback", "recall")
# A transfer row moves from pending to settled on arrival, or to cancelled when its cargo returns (cancel or recall);
# a settled transfer becomes rolled_back once reversed. Other kinds are written settled and never change.
LEDGER_TRANSITIONS = {
    "pending": {"settled", "cancelled"},
    "settled": {"rolled_back"},
    "cancelled": set(),
    "rolled_back": set(),
}


@dataclass(frozen=True)
class LedgerRow:
    tx_id: str
    tick: int
    kind: str
    status: str
    from_player: str | None
    to_player: str | None
    ferrite: int
    prismglass: int
    helium3: int
    mission_id: str | None = None
    reverses: str | None = None

    @property
    def cargo(self) -> Resources:
        return Resources(self.ferrite, self.prismglass, self.helium3)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Ledger:
    """Append-only: rows are never removed and their amounts never change; only a transfer's status moves on."""

    def __init__(self) -> None:
        self._rows: list[LedgerRow] = []
        self._index: dict[str, int] = {}

    @property
    def rows(self) -> tuple[LedgerRow, ...]:
        return tuple(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def get(self, tx_id: str) -> LedgerRow:
        if tx_id not in self._index:
            raise KeyError(f"Unknown transaction: {tx_id}")
        return self._rows[self._index[tx_id]]

    def append(
        self,
        *,
        tick: int,
        kind: str,
        status: str,
        from_player: str | None,
        to_player: str | None,
        cargo: Resources,
        mission_id: str | None = None,
        reverses: str | None = None,
    ) -> LedgerRow:
        if kind not in LEDGER_KINDS:
            raise ValueError(f"Unknown ledger kind: {kind}")
        if status not in LEDGER_TRANSITIONS:
            raise ValueError(f"Unknown ledger status: {status}")
        if kind == "transfer" and status != "pending":
            raise ValueError("A transfer is written pending at departure")
        if kind != "transfer" and status != "settled":
            raise ValueError(f"A {kind} row is written settled")
        if kind in ("cancel", "recall", "rollback") and (
            reverses is None or reverses not in self._index or self.get(reverses).kind != "transfer"
        ):
            raise ValueError(f"A {kind} row must reference an existing transfer")
        row = LedgerRow(
            tx_id=f"TX-{len(self._rows) + 1:06d}",
            tick=tick,
            kind=kind,
            status=status,
            from_player=from_player,
            to_player=to_player,
            mission_id=mission_id,
            reverses=reverses,
            **cargo.to_dict(),
        )
        self._index[row.tx_id] = len(self._rows)
        self._rows.append(row)
        return row

    def set_status(self, tx_id: str, status: str) -> LedgerRow:
        row = self.get(tx_id)
        if row.kind != "transfer":
            raise ValueError(f"{tx_id}: only a transfer's status changes")
        if status not in LEDGER_TRANSITIONS[row.status]:
            raise ValueError(f"{tx_id}: cannot move from {row.status} to {status}")
        updated = replace(row, status=status)
        self._rows[self._index[tx_id]] = updated
        return updated
