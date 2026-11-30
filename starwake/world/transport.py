"""Transport: missions in flight, arrivals, returned cargo and reversals, with the ledger kept in step.

A sender can recall a fleet in flight: the cargo returns at once and a `recall` row records the amount that came
back. While flag `fleet_recall_v2` is on, that amount is the cargo times config `recall_cargo_multiplier`
(1.0 when the key is absent), so a multiplier above 1 creates cargo and the cargo audit no longer adds up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from starwake.world.model import LedgerRow, Mission, Resources, World

RECALL_FLAG = "fleet_recall_v2"
RECALL_MULTIPLIER = "recall_cargo_multiplier"


@dataclass(frozen=True)
class Refusal:
    reason: str


def depart(
    world: World, sender: str, recipient: str, cargo: Resources, travel_ticks: int, kind: str = "transport"
) -> Mission | Refusal:
    """Launch a transfer: the sender is debited and the ledger row and `mission` event are written now."""
    player = world.player(sender)
    origin = world.planet_of(sender)
    destination = world.planet_of(recipient)
    if travel_ticks < 1:
        raise ValueError("travel_ticks must be at least 1")
    if not cargo.covers(Resources()):
        raise ValueError("cargo cannot be negative")
    if not player.may_depart(world.tick):
        return Refusal("sender suspended" if player.suspended else "sender frozen")
    if not origin.stock.covers(cargo):
        return Refusal("insufficient stock")

    origin.stock = origin.stock - cargo
    mission_id = world.next_id("MS")
    row = world.ledger.append(
        tick=world.tick,
        kind="transfer",
        status="pending",
        from_player=sender,
        to_player=recipient,
        cargo=cargo,
        mission_id=mission_id,
    )
    mission = Mission(
        mission_id=mission_id,
        kind=kind,
        owner=sender,
        origin=origin.planet_id,
        destination=destination.planet_id,
        cargo=cargo,
        depart=world.tick,
        arrive=world.tick + travel_ticks,
        target_player=recipient,
        tx_id=row.tx_id,
    )
    world.missions[mission_id] = mission
    world.add_event(
        "mission",
        player_id=sender,
        target_id=recipient,
        data={"mission_id": mission_id, "tx_id": row.tx_id, "kind": kind, "arrive": mission.arrive, **cargo.to_dict()},
    )
    return mission


def step(world: World) -> None:
    """Settle every pending mission due by this tick."""
    for mission in world.missions.values():
        if mission.status != "pending" or mission.arrive > world.tick:
            continue
        destination = world.planets[mission.destination]
        destination.stock = destination.stock + mission.cargo
        mission.status = "settled"
        world.ledger.set_status(mission.tx_id, "settled")
        world.add_event(
            "transfer",
            player_id=mission.owner,
            target_id=mission.target_player,
            data={"mission_id": mission.mission_id, "tx_id": mission.tx_id, **mission.cargo.to_dict()},
        )


def cancel(world: World, tx_id: str) -> LedgerRow:
    """Return a pending transfer's cargo to its sender; raises ValueError unless the transfer is pending."""
    original = world.ledger.get(tx_id)
    if original.kind != "transfer":
        raise ValueError(f"{tx_id}: only transfers can be cancelled")
    world.ledger.set_status(tx_id, "cancelled")
    mission = world.missions[original.mission_id]
    mission.status = "cancelled"
    origin = world.planets[mission.origin]
    origin.stock = origin.stock + mission.cargo
    return _reversal(world, "cancel", original, mission.cargo)


def recall_multiplier(world: World) -> float:
    """What a recall multiplies returned cargo by right now."""
    if not world.flags.is_on(RECALL_FLAG):
        return 1.0
    return float(world.config.get(RECALL_MULTIPLIER, 1.0))


def recall(world: World, tx_id: str) -> LedgerRow | Refusal:
    """The sender calls back a fleet in flight: its cargo, times the recall multiplier, returns now."""
    original = world.ledger.get(tx_id)
    if original.kind != "transfer" or original.status != "pending":
        return Refusal(f"{tx_id} is not a fleet in flight")
    player = world.player(original.from_player)
    if not player.may_depart(world.tick):
        return Refusal("sender suspended" if player.suspended else "sender frozen")
    mission = world.missions[original.mission_id]
    returned = mission.cargo.scaled(recall_multiplier(world))
    world.ledger.set_status(tx_id, "cancelled")
    mission.status = "cancelled"
    origin = world.planets[mission.origin]
    origin.stock = origin.stock + returned
    row = _reversal(world, "recall", original, returned)
    world.add_event(
        "mission",
        player_id=original.from_player,
        target_id=original.to_player,
        data={"mission_id": mission.mission_id, "tx_id": row.tx_id, "kind": "recall", **returned.to_dict()},
    )
    return row


def cancel_pending_from(world: World, player_id: str) -> list[LedgerRow]:
    pending = [
        row.tx_id
        for row in world.ledger.rows
        if row.kind == "transfer" and row.status == "pending" and row.from_player == player_id
    ]
    return [cancel(world, tx_id) for tx_id in pending]


def rollback_transfer(world: World, tx_id: str) -> dict[str, Any]:
    """Reverse a settled transfer as far as the recipient's stock allows."""
    original = world.ledger.get(tx_id)
    if original.kind != "transfer":
        return {"error": f"{tx_id} is a {original.kind} row, not a transfer"}
    if original.status in ("cancelled", "rolled_back"):
        return {"status": "already_in_state"}
    if original.status != "settled":
        return {"error": f"{tx_id} is {original.status}; only settled transfers can be rolled back"}

    recipient = world.planet_of(original.to_player)
    sender = world.planet_of(original.from_player)
    reversed_cargo = recipient.stock.min(original.cargo)
    recipient.stock = recipient.stock - reversed_cargo
    sender.stock = sender.stock + reversed_cargo
    world.ledger.set_status(tx_id, "rolled_back")
    row = _reversal(world, "rollback", original, reversed_cargo)
    result = {"status": "rolled_back", "tx_id": row.tx_id, "reversed": reversed_cargo.to_dict()}
    shortfall = original.cargo - reversed_cargo
    if shortfall.total():
        result.update(status="partial", shortfall=shortfall.to_dict())
    return result


def reversible_transfers(world: World, sender: str, receiver: str) -> list[str]:
    """The settled transfers from `sender` to `receiver`, oldest first."""
    return [row.tx_id for row in _flow(world, sender, receiver) if row.status == "settled"]


def rollback_transfers(world: World, sender: str, receiver: str, tx_ids: list[str]) -> dict[str, Any]:
    """Reverse the listed settled transfers from `sender` to `receiver`, once nothing more can arrive.

    The sender must be frozen, suspended or secured and none of its transfers to `receiver` in flight. A flow that
    also runs back from `receiver` is trade, not pushing, and is refused.
    """
    player = world.player(sender)
    world.player(receiver)
    if not (player.suspended or player.secured or player.is_frozen(world.tick)):
        return {"error": f"{sender} can still send: freeze or suspend it, or secure a hijacked account, first"}
    if any(row.status == "settled" for row in _flow(world, receiver, sender)):
        return {"error": f"{receiver} also sends to {sender}: a flow both ways is trade, not pushing"}
    if len(set(tx_ids)) != len(tx_ids):
        return {"error": "each transfer may be listed once"}
    rows = {row.tx_id: row for row in _flow(world, sender, receiver)}
    in_flight = [tx_id for tx_id, row in rows.items() if row.status == "pending"]
    if in_flight:
        return {
            "error": f"transfers from {sender} to {receiver} still in flight: {in_flight}; call again once they land"
        }
    foreign = [tx_id for tx_id in tx_ids if tx_id not in rows]
    if foreign:
        return {"error": f"not transfers from {sender} to {receiver}: {foreign}"}
    results = {tx_id: rollback_transfer(world, tx_id) for tx_id in tx_ids if rows[tx_id].status == "settled"}
    if not results:
        return {"status": "already_in_state", "transfers": {}}
    partial = any(result["status"] == "partial" for result in results.values())
    return {"status": "partial" if partial else "rolled_back", "transfers": results}


def _flow(world: World, sender: str, receiver: str) -> list[LedgerRow]:
    return [r for r in world.ledger.rows if r.kind == "transfer" and (r.from_player, r.to_player) == (sender, receiver)]


def delivered_cargo(transfer: LedgerRow, returned: Resources | None) -> Resources | None:
    """Cargo still delivered, or None for unsettled transfers and invalid reversals."""
    cargo = transfer.cargo
    if transfer.status == "settled":
        return cargo
    if transfer.status != "rolled_back" or returned is None:
        return None
    if not returned.covers(Resources()) or not cargo.covers(returned):
        return None
    return cargo - returned


def cargo_mismatches(world: World) -> list[str]:
    """Stock plus cargo in flight must equal the starting stock plus everything produced, less what builds spent."""
    held = sum((planet.stock for planet in world.planets.values()), Resources())
    in_flight = _in_flight(world)
    expected = world.initial_stock + world.produced - world.consumed
    if held + in_flight == expected:
        return []
    return [f"cargo: stock {held.to_dict()} + in flight {in_flight.to_dict()} != {expected.to_dict()}"]


def cargo_gap(world: World) -> Resources:
    """How far stock plus cargo in flight is from that expected total; zero when cargo adds up."""
    held = sum((planet.stock for planet in world.planets.values()), Resources())
    return held + _in_flight(world) - (world.initial_stock + world.produced - world.consumed)


def pending_gap(world: World) -> Resources:
    """How far the pending transfer rows are from the cargo actually in flight; zero when they match."""
    pending = sum((r.cargo for r in world.ledger.rows if r.kind == "transfer" and r.status == "pending"), Resources())
    return pending - _in_flight(world)


def ledger_mismatches(world: World) -> list[str]:
    """Check cargo in flight, transfer mission references and reversals."""
    mismatches = []
    pending = sum((r.cargo for r in world.ledger.rows if r.kind == "transfer" and r.status == "pending"), Resources())
    in_flight = _in_flight(world)
    if pending != in_flight:
        mismatches.append(f"ledger: pending rows {pending.to_dict()} != in flight {in_flight.to_dict()}")
    return mismatches + mission_mismatches(world) + reversal_mismatches(world)


def mission_mismatches(world: World) -> list[str]:
    """Report delivered transfers whose mission no longer provides an arrival tick."""
    return [
        f"ledger: {row.tx_id} references missing mission {row.mission_id}"
        for row in world.ledger.rows
        if row.kind == "transfer" and row.status in ("settled", "rolled_back") and row.mission_id not in world.missions
    ]


def reversal_mismatches(world: World) -> list[str]:
    """Every reversal undoes exactly one transfer, once, and every reversed transfer has its reversal row.

    A cancel or recall returns exactly the cargo sent, so a recall that returned more is reported here too.
    """
    rows = world.ledger.rows
    mismatches = []
    expected_status = {"cancel": "cancelled", "recall": "cancelled", "rollback": "rolled_back"}
    reversed_by: dict[str, str] = {}
    for row in rows:
        if row.kind not in expected_status:
            continue
        target = row.reverses
        if target in reversed_by:
            mismatches.append(f"ledger: {target} reversed twice ({reversed_by[target]}, {row.tx_id})")
            continue
        reversed_by[target] = row.tx_id
        try:
            original = world.ledger.get(target)
        except KeyError:
            mismatches.append(f"ledger: {row.tx_id} reverses unknown {target}")
            continue
        if original.kind != "transfer" or original.status != expected_status[row.kind]:
            mismatches.append(f"ledger: {row.tx_id} reverses {target}, a {original.status} {original.kind}")
            continue
        cargo, original_cargo = row.cargo, original.cargo
        if row.kind in ("cancel", "recall") and cargo != original_cargo:
            mismatches.append(
                f"ledger: {row.tx_id} {row.kind} cargo {cargo.to_dict()} != {target} cargo {original_cargo.to_dict()}"
                + (
                    f" (sent and recalled by {original.from_player}); recalls run under feature flag {RECALL_FLAG}"
                    if row.kind == "recall"
                    else ""
                )
            )
        elif row.kind == "rollback" and not (cargo.covers(Resources()) and original_cargo.covers(cargo)):
            mismatches.append(
                f"ledger: {row.tx_id} rollback cargo {cargo.to_dict()} outside zero to "
                f"{target} cargo {original_cargo.to_dict()}"
            )
    for row in rows:
        if row.kind == "transfer" and row.status in ("cancelled", "rolled_back") and row.tx_id not in reversed_by:
            mismatches.append(f"ledger: {row.tx_id} is {row.status} with no reversal row")
    return mismatches


def _reversal(world: World, kind: str, original: LedgerRow, cargo: Resources) -> LedgerRow:
    # Written as the reverse move, recipient to sender, so the row reads as the flow it records.
    return world.ledger.append(
        tick=world.tick,
        kind=kind,
        status="settled",
        from_player=original.to_player,
        to_player=original.from_player,
        cargo=cargo,
        mission_id=original.mission_id,
        reverses=original.tx_id,
    )


def _in_flight(world: World) -> Resources:
    return sum((m.cargo for m in world.missions.values() if m.status == "pending"), Resources())
