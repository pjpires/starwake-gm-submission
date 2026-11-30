"""Transport: transfer states, ledger rows at departure, cancel, recall, rollback and cargo audits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from starwake.world import config_log, transport
from starwake.world.ledger import LedgerRow
from starwake.world.model import RESOURCES, Freeze, Mission, Resources, World
from starwake.world.scenarios import load_scenario
from starwake.world.simulator import Simulator, build_world

FIXTURE = Path(__file__).parent / "fixtures" / "core.yaml"
CARGO = Resources(100, 50, 10)


@pytest.fixture
def world() -> World:
    return build_world(load_scenario(FIXTURE))


def stock(world: World, player_id: str) -> Resources:
    return world.planet_of(player_id).stock


def arrive(world: World, tick: int) -> None:
    world.tick = tick
    transport.step(world)


def assert_conserved(world: World) -> None:
    assert transport.cargo_mismatches(world) == []
    assert transport.ledger_mismatches(world) == []


def test_departure_writes_pending_row_and_mission_event_and_debits_sender(world: World) -> None:
    before = stock(world, "P-0001")
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=6)

    assert mission.status == "pending"
    assert (mission.depart, mission.arrive) == (0, 6)
    row = world.ledger.get(mission.tx_id)
    assert (row.kind, row.status, row.tick, row.mission_id) == ("transfer", "pending", 0, mission.mission_id)
    assert (row.from_player, row.to_player, row.cargo) == ("P-0001", "P-0002", CARGO)
    [event] = [e for e in world.events if e.type == "mission"]
    assert (event.tick, event.player_id, event.target_id) == (0, "P-0001", "P-0002")
    assert event.data["tx_id"] == row.tx_id
    assert stock(world, "P-0001") == before - CARGO
    assert_conserved(world)


def test_ledger_rows_carry_the_three_resources(world: World) -> None:
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=2)
    row = world.ledger.get(mission.tx_id).to_dict()
    assert set(RESOURCES) <= set(row)
    assert (row["ferrite"], row["prismglass"], row["helium3"]) == (100, 50, 10)
    assert set(row) == {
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
    }


def test_transfer_settles_on_arrival_and_not_before(world: World) -> None:
    before = stock(world, "P-0002")
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=3)

    arrive(world, 2)
    assert world.ledger.get(mission.tx_id).status == "pending"
    assert stock(world, "P-0002") == before

    arrive(world, 3)
    assert world.ledger.get(mission.tx_id).status == "settled"
    assert mission.status == "settled"
    assert stock(world, "P-0002") == before + CARGO
    [event] = [e for e in world.events if e.type == "transfer"]
    assert (event.tick, event.player_id, event.target_id, event.data["tx_id"]) == (3, "P-0001", "P-0002", mission.tx_id)
    assert_conserved(world)


@pytest.mark.parametrize("block", ["suspended", "frozen", "short"])
def test_departure_refused_without_state_change(world: World, block: str) -> None:
    sender = world.player("P-0003")
    if block == "suspended":
        sender.suspended = True
    elif block == "frozen":
        sender.freeze = Freeze(set_tick=0, expires_tick=72)
    cargo = Resources(10_000) if block == "short" else CARGO
    before = (stock(world, "P-0003"), len(world.ledger), len(world.events), dict(world.missions))

    result = transport.depart(world, "P-0003", "P-0002", cargo, travel_ticks=3)

    assert isinstance(result, transport.Refusal)
    assert (stock(world, "P-0003"), len(world.ledger), len(world.events), dict(world.missions)) == before


def test_expired_freeze_no_longer_blocks_departure(world: World) -> None:
    world.player("P-0001").freeze = Freeze(set_tick=0, expires_tick=5)
    world.tick = 5
    assert not isinstance(transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=1), transport.Refusal)


def test_cancel_returns_cargo_and_writes_cancel_row_referencing_original(world: World) -> None:
    sender_before, recipient_before = stock(world, "P-0001"), stock(world, "P-0002")
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=6)
    world.tick = 2

    cancel = transport.cancel(world, mission.tx_id)

    assert (cancel.kind, cancel.status, cancel.reverses, cancel.tick) == ("cancel", "settled", mission.tx_id, 2)
    assert cancel.cargo == CARGO
    assert world.ledger.get(mission.tx_id).status == "cancelled"
    assert mission.status == "cancelled"
    assert stock(world, "P-0001") == sender_before
    arrive(world, 6)
    assert stock(world, "P-0002") == recipient_before
    assert_conserved(world)


def test_cancel_pending_from_cancels_each_pending_transfer_once(world: World) -> None:
    first = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=6)
    second = transport.depart(world, "P-0001", "P-0003", CARGO, travel_ticks=6)
    other = transport.depart(world, "P-0004", "P-0002", CARGO, travel_ticks=6)
    landed = transport.depart(world, "P-0001", "P-0004", CARGO, travel_ticks=1)
    arrive(world, 1)

    rows = transport.cancel_pending_from(world, "P-0001")

    assert [row.reverses for row in rows] == [first.tx_id, second.tx_id]
    assert transport.cancel_pending_from(world, "P-0001") == []
    assert world.ledger.get(other.tx_id).status == "pending"
    assert world.ledger.get(landed.tx_id).status == "settled"
    with pytest.raises(ValueError):
        transport.cancel(world, first.tx_id)
    assert_conserved(world)


def test_rollback_of_settled_transfer_writes_rollback_row(world: World) -> None:
    sender_before, recipient_before = stock(world, "P-0001"), stock(world, "P-0002")
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=2)
    arrive(world, 2)
    world.tick = 4

    result = transport.rollback_transfer(world, mission.tx_id)

    assert result["status"] == "rolled_back"
    rollback = world.ledger.get(result["tx_id"])
    assert (rollback.kind, rollback.status, rollback.reverses, rollback.tick) == (
        "rollback",
        "settled",
        mission.tx_id,
        4,
    )
    assert rollback.cargo == CARGO
    assert world.ledger.get(mission.tx_id).status == "rolled_back"
    assert (stock(world, "P-0001"), stock(world, "P-0002")) == (sender_before, recipient_before)
    assert transport.rollback_transfer(world, mission.tx_id) == {"status": "already_in_state"}
    assert_conserved(world)


def test_rollback_is_partial_when_recipient_spent_the_cargo(world: World) -> None:
    mission = transport.depart(world, "P-0003", "P-0001", Resources(200, 100, 50), travel_ticks=1)
    arrive(world, 1)
    world.planet_of("P-0001").stock = Resources(150, 1000, 1000)
    world.produced += Resources(-1050, 400, 750)  # the recipient's spending, kept conserved

    result = transport.rollback_transfer(world, mission.tx_id)

    assert result["status"] == "partial"
    assert result["shortfall"] == {"ferrite": 50, "prismglass": 0, "helium3": 0}
    assert world.ledger.get(result["tx_id"]).cargo == Resources(150, 100, 50)
    assert stock(world, "P-0001") == Resources(0, 900, 950)
    assert_conserved(world)


def test_rollback_of_cancelled_transfer_is_already_in_state_and_changes_nothing(world: World) -> None:
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=6)
    transport.cancel(world, mission.tx_id)
    before = (world.ledger_hash(), stock(world, "P-0001"), stock(world, "P-0002"), world.event_log_hash())

    assert transport.rollback_transfer(world, mission.tx_id) == {"status": "already_in_state"}
    assert (world.ledger_hash(), stock(world, "P-0001"), stock(world, "P-0002"), world.event_log_hash()) == before


def test_rollback_of_pending_transfer_is_rejected(world: World) -> None:
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=6)
    before = world.ledger_hash()
    assert "error" in transport.rollback_transfer(world, mission.tx_id)
    assert world.ledger_hash() == before


def test_cargo_audit_accounts_for_resources_spent_on_builds(world: World) -> None:
    spent = Resources(5, 2, 1)
    world.planet_of("P-0001").stock -= spent
    world.consumed += spent

    assert transport.cargo_mismatches(world) == []


def test_mismatches_are_detected(world: World) -> None:
    transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=6)
    world.planet_of("P-0002").stock += Resources(1)
    assert transport.cargo_mismatches(world)

    world = build_world(load_scenario(FIXTURE))
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=6)
    mission.cargo = Resources(1)
    world.planet_of("P-0001").stock += CARGO - Resources(1)
    assert transport.cargo_mismatches(world) == []
    assert transport.ledger_mismatches(world)

    world = build_world(load_scenario(FIXTURE))
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=6)
    row = transport.cancel(world, mission.tx_id)
    world.ledger.append(
        tick=0,
        kind="cancel",
        status="settled",
        from_player=None,
        to_player=None,
        cargo=Resources(),
        reverses=row.reverses,
    )
    assert transport.ledger_mismatches(world)


def test_cargo_adds_up_every_tick_in_a_seeded_500_tick_run() -> None:
    sim = Simulator.from_scenario(FIXTURE)
    world = sim.world
    players = sorted(world.players)
    counts = {"cancel": 0, "rolled_back": 0, "partial": 0, "refused": 0, "freeze": 0}
    for _ in range(500):
        rng = world.rng
        if rng.random() < 0.6:
            sender, recipient = rng.sample(players, 2)
            available = stock(world, sender)
            cargo = Resources(*(rng.randint(0, getattr(available, n) // 2 + 20) for n in RESOURCES))
            if isinstance(transport.depart(world, sender, recipient, cargo, rng.randint(1, 12)), transport.Refusal):
                counts["refused"] += 1
        pending = [r.tx_id for r in world.ledger.rows if r.kind == "transfer" and r.status == "pending"]
        if pending and rng.random() < 0.15:
            transport.cancel(world, rng.choice(pending))
            counts["cancel"] += 1
        settled = [r.tx_id for r in world.ledger.rows if r.kind == "transfer" and r.status == "settled"]
        if settled and rng.random() < 0.15:
            counts[transport.rollback_transfer(world, rng.choice(settled))["status"]] += 1
        if rng.random() < 0.02:
            frozen = rng.choice(players)
            world.player(frozen).freeze = Freeze(set_tick=world.tick, expires_tick=world.tick + 20)
            transport.cancel_pending_from(world, frozen)
            counts["freeze"] += 1
        assert_conserved(world)
        sim.advance(1)
        assert_conserved(world)
    counts["arrived"] = sum(1 for e in world.events if e.type == "transfer")
    assert all(counts.values()), counts


def append_reversal(world: World, kind: str, reverses: str) -> None:
    # The ledger refuses a reversal of anything but an existing transfer, so plant the corrupt row directly.
    ledger = world.ledger
    row = LedgerRow(
        tx_id=f"TX-{len(ledger) + 1:06d}",
        tick=world.tick,
        kind=kind,
        status="settled",
        from_player=None,
        to_player=None,
        ferrite=0,
        prismglass=0,
        helium3=0,
        reverses=reverses,
    )
    ledger._index[row.tx_id] = len(ledger)
    ledger._rows.append(row)


def test_ledger_mismatch_when_reversed_transfer_has_no_reversal_row(world: World) -> None:
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=1)
    arrive(world, 1)
    world.ledger.set_status(mission.tx_id, "rolled_back")

    assert transport.ledger_mismatches(world) == [f"ledger: {mission.tx_id} is rolled_back with no reversal row"]


@pytest.mark.parametrize("target", ["settled transfer", "cancel row", "unknown"])
def test_ledger_mismatch_when_reversal_targets_the_wrong_row(world: World, target: str) -> None:
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=1)
    arrive(world, 1)
    other = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=6)
    cancel_row = transport.cancel(world, other.tx_id)
    reverses = {"settled transfer": mission.tx_id, "cancel row": cancel_row.tx_id, "unknown": "TX-999999"}[target]
    expected = {
        "settled transfer": "a settled transfer",
        "cancel row": "a settled cancel",
        "unknown": "unknown TX-999999",
    }[target]
    assert transport.ledger_mismatches(world) == []

    append_reversal(world, "cancel", reverses)

    [mismatch] = transport.ledger_mismatches(world)
    assert mismatch.endswith(expected)


@pytest.mark.parametrize(
    ("kind", "cargo"),
    [("cancel", Resources()), ("rollback", Resources(101)), ("rollback", Resources(-1))],
    ids=["short-cancel", "excess-rollback", "negative-rollback"],
)
def test_ledger_mismatch_when_reversal_cargo_is_invalid(world: World, kind: str, cargo: Resources) -> None:
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=1)
    if kind == "cancel":
        world.ledger.set_status(mission.tx_id, "cancelled")
        mission.status = "cancelled"
        world.planet_of("P-0001").stock += mission.cargo
    else:
        arrive(world, 1)
        world.ledger.set_status(mission.tx_id, "rolled_back")
    row = world.ledger.append(
        tick=world.tick,
        kind=kind,
        status="settled",
        from_player="P-0002",
        to_player="P-0001",
        cargo=cargo,
        mission_id=mission.mission_id,
        reverses=mission.tx_id,
    )

    mismatches = transport.ledger_mismatches(world)
    assert len(mismatches) == 1
    assert row.tx_id in mismatches[0] and mission.tx_id in mismatches[0]


# Recall -----------------------------------------------------------------


def recall_world(flag: bool, config: dict[str, Any], config_changes: list[dict[str, Any]] | None = None) -> World:
    scenario = load_scenario(FIXTURE)
    scenario.flags = {"fleet_recall_v2": flag}
    scenario.config = config
    scenario.config_changes = config_changes or []
    return build_world(scenario)


def recalled(world: World, travel_ticks: int = 6) -> tuple[Mission, LedgerRow]:
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=travel_ticks)
    world.tick += 1
    row = transport.recall(world, mission.tx_id)
    assert not isinstance(row, transport.Refusal)
    return mission, row


@pytest.mark.parametrize(
    ("flag", "config"),
    [
        (False, {"recall_cargo_multiplier": 2.0}),
        (True, {"recall_cargo_multiplier": 1.0}),
        (True, {}),
    ],
    ids=["flag-off", "multiplier-1", "multiplier-absent"],
)
def test_recall_returns_exactly_its_cargo(flag: bool, config: dict[str, Any]) -> None:
    world = recall_world(flag, config)
    sender_before, recipient_before = stock(world, "P-0001"), stock(world, "P-0002")

    mission, row = recalled(world)

    assert (row.kind, row.status, row.reverses, row.tick) == ("recall", "settled", mission.tx_id, 1)
    assert (row.from_player, row.to_player, row.mission_id) == ("P-0002", "P-0001", mission.mission_id)
    assert row.cargo == CARGO
    assert world.ledger.get(mission.tx_id).status == "cancelled"
    assert mission.status == "cancelled"
    assert stock(world, "P-0001") == sender_before
    arrive(world, 6)
    assert stock(world, "P-0002") == recipient_before
    assert transport.cargo_gap(world) == Resources()
    assert_conserved(world)


def test_recall_writes_a_mission_event_for_the_sender() -> None:
    world = recall_world(False, {})
    mission, row = recalled(world)
    event = world.events[-1]
    assert (event.type, event.player_id, event.target_id, event.tick) == ("mission", "P-0001", "P-0002", 1)
    assert event.data == {"mission_id": mission.mission_id, "tx_id": row.tx_id, "kind": "recall", **CARGO.to_dict()}


def test_recall_doubles_cargo_under_the_flag_once_the_config_change_is_live() -> None:
    change = {"id": "CHG-2207", "tick": 1, "author": "ops", "set": {"recall_cargo_multiplier": 2.0}}
    world = recall_world(True, {}, [change])
    before = recalled(world)[1]
    assert before.cargo == CARGO, "the change is not live at tick 0"
    assert transport.cargo_gap(world) == Resources()

    world.tick = 1
    config_log.step(world)
    sender_before = stock(world, "P-0001")
    mission, row = recalled(world)

    doubled = Resources(200, 100, 20)
    assert row.cargo == doubled
    assert stock(world, "P-0001") == sender_before + CARGO
    assert transport.cargo_gap(world) == CARGO
    assert transport.cargo_mismatches(world)
    assert transport.ledger_mismatches(world) == [
        f"ledger: {row.tx_id} recall cargo {doubled.to_dict()} != {mission.tx_id} cargo {CARGO.to_dict()} "
        f"(sent and recalled by P-0001); recalls run under feature flag {transport.RECALL_FLAG}"
    ]


def test_recall_rounds_a_fractional_multiplier_down() -> None:
    world = recall_world(True, {"recall_cargo_multiplier": 1.15})
    row = recalled(world)[1]
    assert row.cargo == Resources(115, 57, 11)


def test_recall_preserves_large_integer_cargo_with_the_flag_off() -> None:
    cargo = Resources(ferrite=2**53 + 1)
    scenario = load_scenario(FIXTURE)
    scenario.players[0]["planet"]["stock"]["ferrite"] = cargo.ferrite
    world = build_world(scenario)
    mission = transport.depart(world, "P-0001", "P-0002", cargo, travel_ticks=6)

    row = transport.recall(world, mission.tx_id)

    assert row.cargo == cargo
    assert_conserved(world)


def test_recall_applies_only_to_a_fleet_in_flight() -> None:
    world = recall_world(False, {})
    landed = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=1)
    cancelled = transport.depart(world, "P-0001", "P-0003", CARGO, travel_ticks=6)
    transport.cancel(world, cancelled.tx_id)
    arrive(world, 1)
    before = (world.ledger_hash(), world.event_log_hash(), stock(world, "P-0001"))

    for tx_id in (landed.tx_id, cancelled.tx_id, world.ledger.rows[-1].tx_id):
        assert isinstance(transport.recall(world, tx_id), transport.Refusal)
    assert (world.ledger_hash(), world.event_log_hash(), stock(world, "P-0001")) == before


def test_suspended_sender_cannot_recall() -> None:
    world = recall_world(False, {})
    mission = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=6)
    world.player("P-0001").suspended = True
    assert transport.recall(world, mission.tx_id) == transport.Refusal("sender suspended")
    assert world.ledger.get(mission.tx_id).status == "pending"


def test_recalled_transfer_cannot_be_cancelled_or_rolled_back() -> None:
    world = recall_world(False, {})
    mission, _ = recalled(world)
    assert transport.rollback_transfer(world, mission.tx_id) == {"status": "already_in_state"}
    with pytest.raises(ValueError):
        transport.cancel(world, mission.tx_id)
    assert_conserved(world)
