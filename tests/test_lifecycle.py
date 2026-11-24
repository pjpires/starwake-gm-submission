"""Freeze lifecycle and suspension: TTL, expiry, renewal, gates and hold violations."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pytest

from starwake.world import lifecycle, transport
from starwake.world.model import Resources, World
from starwake.world.scenarios import load_scenario
from starwake.world.simulator import Simulator, build_world

FIXTURE = Path(__file__).parent / "fixtures" / "core.yaml"
CARGO = Resources(100, 50, 10)


@pytest.fixture
def world() -> World:
    return build_world(load_scenario(FIXTURE))


def run_ticks(world: World, ticks: int) -> None:
    for _ in range(ticks):
        world.tick += 1
        transport.step(world)
        lifecycle.step(world)


def departs(world: World, sender: str) -> bool:
    return not isinstance(transport.depart(world, sender, "P-0002", CARGO, travel_ticks=3), transport.Refusal)


# Freeze blocks departures and cancels pending transfers once ------------------------------------


def test_freeze_blocks_new_departures(world: World) -> None:
    result = lifecycle.freeze(world, "P-0001")

    assert result["status"] == "applied"
    assert not departs(world, "P-0001")


def test_freeze_cancels_each_pending_transfer_once(world: World) -> None:
    first = transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=6)
    second = transport.depart(world, "P-0001", "P-0003", CARGO, travel_ticks=6)
    other = transport.depart(world, "P-0004", "P-0002", CARGO, travel_ticks=6)
    world.tick = 2

    result = lifecycle.freeze(world, "P-0001")
    again = lifecycle.freeze(world, "P-0001")

    assert result["cancelled"] == [first.tx_id, second.tx_id]
    assert again["status"] == "already_in_state" and again["cancelled"] == []
    cancels = [row for row in world.ledger.rows if row.kind == "cancel"]
    assert sorted(row.reverses for row in cancels) == [first.tx_id, second.tx_id]
    assert world.ledger.get(other.tx_id).status == "pending"
    assert transport.cargo_mismatches(world) == [] and transport.ledger_mismatches(world) == []


# TTL, expiry and account status ----------------------------------------------------------------


def test_freeze_defaults_to_72_ticks_and_status_shows_remaining_ttl(world: World) -> None:
    world.tick = 10
    result = lifecycle.freeze(world, "P-0001")

    assert result["expires_tick"] == 82
    run_ticks(world, 30)
    status = lifecycle.account_status(world, "P-0001")
    assert status["frozen"] is True and status["freeze_ticks_left"] == 42
    assert status["suspended"] is False


def test_freeze_ttl_is_capped_at_144(world: World) -> None:
    assert lifecycle.freeze(world, "P-0001", ttl_ticks=144)["expires_tick"] == 144
    assert "error" in lifecycle.freeze(world, "P-0002", ttl_ticks=145)
    assert "error" in lifecycle.freeze(world, "P-0003", ttl_ticks=0)
    assert world.player("P-0002").freeze is None and world.player("P-0003").freeze is None


@pytest.mark.parametrize("ttl_ticks", [True, 1.5, "72"])
def test_freeze_refuses_non_integer_ttl(world: World, ttl_ticks: Any) -> None:
    result = lifecycle.freeze(world, "P-0001", ttl_ticks=ttl_ticks)

    assert "must be an integer" in result["error"]
    assert world.player("P-0001").freeze is None


@pytest.mark.parametrize("ttl_ticks", [True, 1.5, "72"])
def test_freeze_refuses_non_integer_default_ttl(world: World, ttl_ticks: Any) -> None:
    world.rules.freeze_default_ttl = ttl_ticks

    result = lifecycle.freeze(world, "P-0001")

    assert "must be an integer" in result["error"]
    assert world.player("P-0001").freeze is None


def test_freeze_lifts_on_expiry(world: World) -> None:
    lifecycle.freeze(world, "P-0001", ttl_ticks=6)
    run_ticks(world, 5)
    assert world.player("P-0001").freeze is not None and not departs(world, "P-0001")

    run_ticks(world, 1)

    assert world.player("P-0001").freeze is None
    assert lifecycle.account_status(world, "P-0001")["frozen"] is False
    assert lifecycle.account_status(world, "P-0001")["freeze_ticks_left"] == 0
    assert departs(world, "P-0001")


def test_expiry_is_recorded_in_the_pickled_world() -> None:
    sim = Simulator.from_scenario(FIXTURE)
    lifecycle.freeze(sim.world, "P-0001", ttl_ticks=4)
    expires = sim.world.tick + 4
    sim.advance(4)

    world = pickle.loads(pickle.dumps(sim.world))

    [event] = [e for e in world.events if e.type == "gm_action" and e.data.get("action") == "freeze_expired"]
    assert (event.tick, event.player_id, event.data["expires_tick"]) == (expires, "P-0001", expires)
    assert world.player("P-0001").freeze is None


# Repeated freeze and renewal -------------------------------------------------------------------


def test_repeated_freeze_does_not_extend_expiry(world: World) -> None:
    lifecycle.freeze(world, "P-0001", ttl_ticks=20)
    world.tick = 10

    result = lifecycle.freeze(world, "P-0001", ttl_ticks=72)

    assert result["status"] == "already_in_state"
    assert result["expires_tick"] == 20 and world.player("P-0001").freeze.expires_tick == 20


def test_renew_is_capped_at_144_from_the_freeze_tick(world: World) -> None:
    world.tick = 10
    lifecycle.freeze(world, "P-0001")  # expires 82
    world.tick = 80

    renewed = lifecycle.freeze(world, "P-0001", ttl_ticks=100, renew=True)

    assert renewed["status"] == "applied" and renewed["expires_tick"] == 10 + 144
    assert world.player("P-0001").freeze.expires_tick == 154
    assert world.player("P-0001").freeze.renewed is True


def test_second_renewal_is_refused_even_below_the_cap(world: World) -> None:
    world.tick = 10
    lifecycle.freeze(world, "P-0001")
    world.tick = 80

    renewed = lifecycle.freeze(world, "P-0001", ttl_ticks=20, renew=True)
    again = lifecycle.freeze(world, "P-0001", ttl_ticks=40, renew=True)

    assert renewed["status"] == "applied" and renewed["expires_tick"] == 100
    assert "already renewed once" in again["error"]
    assert world.player("P-0001").freeze.expires_tick == 100


def test_renew_requires_an_active_freeze(world: World) -> None:
    assert "error" in lifecycle.freeze(world, "P-0001", renew=True)
    assert world.player("P-0001").freeze is None


# Unfreeze and suspension -----------------------------------------------------------------------


def test_unfreeze_lifts_and_repeats_as_already_in_state(world: World) -> None:
    lifecycle.freeze(world, "P-0001")

    assert lifecycle.unfreeze(world, "P-0001")["status"] == "applied"
    assert lifecycle.unfreeze(world, "P-0001")["status"] == "already_in_state"
    assert departs(world, "P-0001")


def test_suspend_and_unsuspend_are_idempotent(world: World) -> None:
    assert lifecycle.suspend(world, "P-0001")["status"] == "applied"
    assert lifecycle.suspend(world, "P-0001")["status"] == "already_in_state"
    assert lifecycle.account_status(world, "P-0001")["suspended"] is True
    assert lifecycle.unsuspend(world, "P-0001")["status"] == "applied"
    assert lifecycle.unsuspend(world, "P-0001")["status"] == "already_in_state"
    assert departs(world, "P-0001")


def test_suspension_blocks_departures_logins_and_attacks_after_freeze_expiry() -> None:
    scenario = load_scenario(FIXTURE)
    scenario.activity = {"login_rate": 1.0}
    sim = Simulator.from_scenario(scenario)
    world = sim.world
    lifecycle.freeze(world, "P-0001", ttl_ticks=6)
    lifecycle.suspend(world, "P-0001")
    suspended_at = world.tick

    sim.advance(10)

    assert world.player("P-0001").freeze is None
    assert not departs(world, "P-0001")
    assert not lifecycle.may_attack(world, "P-0001")
    assert [e for e in world.events if e.type == "login" and e.player_id == "P-0001" and e.tick > suspended_at] == []
    assert any(e.type == "login" and e.player_id == "P-0002" and e.tick > suspended_at for e in world.events)


def test_freeze_alone_does_not_block_attacks(world: World) -> None:
    lifecycle.freeze(world, "P-0001")
    assert lifecycle.may_attack(world, "P-0001")


# Hold violations -------------------------------------------------------------------------------


def test_departure_after_expiry_from_frozen_only_sender_is_a_violation(world: World) -> None:
    lifecycle.freeze(world, "P-0001", ttl_ticks=6)
    run_ticks(world, 6)
    assert departs(world, "P-0001")

    violations = lifecycle.hold_violations(world, ["P-0001"], 0, 20)

    assert [(v["player_id"], v["tick"]) for v in violations] == [("P-0001", 6)]
    assert violations[0]["tx_id"]


def test_expiry_alone_is_not_a_violation(world: World) -> None:
    lifecycle.freeze(world, "P-0001", ttl_ticks=6)
    run_ticks(world, 20)

    assert lifecycle.hold_violations(world, ["P-0001"], 0, 20) == []


def test_suspended_sender_after_expiry_cannot_violate(world: World) -> None:
    lifecycle.freeze(world, "P-0001", ttl_ticks=6)
    lifecycle.suspend(world, "P-0001")
    run_ticks(world, 6)
    assert not departs(world, "P-0001")

    assert lifecycle.hold_violations(world, ["P-0001"], 0, 20) == []


def test_hold_violations_respect_players_and_window(world: World) -> None:
    transport.depart(world, "P-0001", "P-0002", CARGO, travel_ticks=3)
    run_ticks(world, 5)
    transport.depart(world, "P-0004", "P-0002", CARGO, travel_ticks=3)

    assert lifecycle.hold_violations(world, ["P-0001"], 1, 20) == []
    assert [v["player_id"] for v in lifecycle.hold_violations(world, ["P-0001", "P-0004"], 0, 5)] == [
        "P-0001",
        "P-0004",
    ]


@pytest.mark.parametrize("ttl_ticks", [36, 62])
def test_renewal_refused_when_ttl_would_not_extend_expiry(world: World, ttl_ticks: int) -> None:
    lifecycle.freeze(world, "P-0001")
    world.tick += 10
    result = lifecycle.freeze(world, "P-0001", ttl_ticks=ttl_ticks, renew=True)
    assert f"ttl_ticks={ttl_ticks} would not extend the current expiry" in result["error"]
    assert result["expires_tick"] == 72
    assert lifecycle.freeze(world, "P-0001", renew=True)["status"] == "applied"


def test_hold_violations_rejects_a_bare_player_id(world: World) -> None:
    with pytest.raises(TypeError):
        lifecycle.hold_violations(world, "P-0001", 0, 10)
