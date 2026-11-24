"""Transaction records, status transitions, and reversals."""

import dataclasses

import pytest

from starwake.world.ledger import Ledger, LedgerRow
from starwake.world.resources import Resources


def test_ledger_rows_match_the_schema_and_the_ledger_is_append_only() -> None:
    assert [f.name for f in dataclasses.fields(LedgerRow)] == [
        "tx_id",
        "tick",
        "kind",
        "status",
        "from_player",
        "to_player",
        "ferrite",
        "prismglass",
        "helium3",
        "mission_id",
        "reverses",
    ]
    ledger = Ledger()
    row = ledger.append(
        tick=1, kind="transfer", status="pending", from_player="P-1", to_player="P-2", cargo=Resources(5, 0, 0)
    )
    assert row.tx_id == "TX-000001"
    with pytest.raises(dataclasses.FrozenInstanceError):
        row.ferrite = 0  # type: ignore[misc]
    assert isinstance(ledger.rows, tuple)
    assert not hasattr(ledger, "remove") and not hasattr(ledger, "pop")
    ledger.set_status("TX-000001", "settled")
    assert ledger.rows == (dataclasses.replace(row, status="settled"),)
    assert ledger.get(row.tx_id) == ledger.rows[0]
    with pytest.raises(ValueError):
        ledger.set_status("TX-000001", "pending")


def test_only_a_transfer_status_moves_and_other_rows_are_written_settled() -> None:
    ledger = Ledger()
    cargo = Resources(1, 0, 0)
    with pytest.raises(ValueError):
        ledger.append(tick=1, kind="cancel", status="pending", from_player="a", to_player="b", cargo=cargo)
    with pytest.raises(ValueError):
        ledger.append(tick=1, kind="transfer", status="rolled_back", from_player="a", to_player="b", cargo=cargo)
    transfer = ledger.append(tick=1, kind="transfer", status="pending", from_player="a", to_player="b", cargo=cargo)
    row = ledger.append(
        tick=1, kind="recall", status="settled", from_player="b", to_player="a", cargo=cargo, reverses=transfer.tx_id
    )
    with pytest.raises(ValueError):
        ledger.set_status(row.tx_id, "rolled_back")


@pytest.mark.parametrize(
    ("kind", "original_status"), [("cancel", "pending"), ("recall", "pending"), ("rollback", "settled")]
)
def test_reversal_references_an_existing_transfer(kind: str, original_status: str) -> None:
    ledger = Ledger()
    cargo = Resources(1)
    first = ledger.append(tick=1, kind="transfer", status="pending", from_player="a", to_player="b", cargo=cargo)
    recall = ledger.append(
        tick=1, kind="recall", status="settled", from_player="b", to_player="a", cargo=cargo, reverses=first.tx_id
    )
    transfer = ledger.append(tick=1, kind="transfer", status="pending", from_player="a", to_player="b", cargo=cargo)
    if original_status == "settled":
        transfer = ledger.set_status(transfer.tx_id, original_status)

    for invalid_reference in (None, "TX-999999", recall.tx_id):
        with pytest.raises(ValueError, match="must reference an existing transfer"):
            ledger.append(
                tick=2,
                kind=kind,
                status="settled",
                from_player="b",
                to_player="a",
                cargo=cargo,
                reverses=invalid_reference,
            )
    assert ledger.rows == (first, recall, transfer)

    reversal = ledger.append(
        tick=2,
        kind=kind,
        status="settled",
        from_player="b",
        to_player="a",
        cargo=cargo,
        reverses=transfer.tx_id,
    )
    assert ledger.rows == (first, recall, transfer, reversal)
    assert reversal.reverses == transfer.tx_id
