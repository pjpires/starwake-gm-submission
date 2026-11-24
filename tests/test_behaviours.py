"""Seeded background behaviours: one of each archetype over a simulated day."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from starwake.world import behaviours, model, transport
from starwake.world.clock import TICKS_PER_DAY
from starwake.world.model import Freeze, Resources, World
from starwake.world.scenarios import Scenario, load_scenario
from starwake.world.simulator import Simulator, build_world

FIXTURE = Path(__file__).parent / "fixtures" / "behaviours.yaml"
TRADERS = ("P-0102", "P-0103")
RAIDER = "P-0104"
LEADER = "P-0107"
MEMBERS = ("P-0108", "P-0109")
HOUSEHOLD = ("P-0110", "P-0111")


def run_day(scenario: Scenario | None = None, check_every_tick: bool = False) -> World:
    sim = Simulator.from_scenario(scenario or load_scenario(FIXTURE))
    for _ in range(TICKS_PER_DAY):
        sim.advance(1)
        if check_every_tick:
            assert transport.cargo_mismatches(sim.world) == []
            assert transport.ledger_mismatches(sim.world) == []
    return sim.world


@pytest.fixture(scope="module")
def day() -> World:
    return run_day()


def missions(world: World, sender: str, recipient: str) -> list[model.Event]:
    return [e for e in world.events if e.type == "mission" and e.player_id == sender and e.target_id == recipient]


def test_cargo_adds_up_every_tick_of_a_seeded_day() -> None:
    world = run_day(check_every_tick=True)
    assert world.tick == TICKS_PER_DAY


def test_raider_attacks_stay_within_the_daily_limit_per_target(day: World) -> None:
    attacks = [e for e in day.events if e.type == "attack"]
    assert attacks and {e.player_id for e in attacks} == {RAIDER}
    per_target_day = Counter((e.player_id, e.target_id, e.tick // TICKS_PER_DAY) for e in attacks)
    assert max(per_target_day.values()) == day.rules.attacks_per_target_per_day == 6


def test_raider_limit_spans_a_calendar_day_and_respects_the_attack_gate() -> None:
    scenario = load_scenario(FIXTURE)
    sim = Simulator.from_scenario(scenario)
    sim.world.player(RAIDER).attack_restricted_until = 30
    sim.advance(2 * TICKS_PER_DAY)
    attacks = [e for e in sim.world.events if e.type == "attack"]
    assert min(e.tick for e in attacks) >= 30
    per_target_day = Counter((e.target_id, e.tick // TICKS_PER_DAY) for e in attacks)
    assert set(per_target_day.values()) == {6}
    assert {day for _, day in per_target_day} == {0, 1}


def test_same_seed_same_behaviour_trace() -> None:
    first, second = run_day(), run_day()
    assert first.event_log_hash() == second.event_log_hash()
    assert first.ledger_hash() == second.ledger_hash()
    assert len(first.ledger) > 0


def test_different_seed_different_trace() -> None:
    scenario = load_scenario(FIXTURE)
    scenario.seed = 12
    assert run_day(scenario).event_log_hash() != run_day().event_log_hash()


def test_miner_builds_and_spends_stock(day: World) -> None:
    builds = [e for e in day.events if e.type == "build"]
    assert builds and {e.player_id for e in builds} == {"P-0101"}
    spent = sum((Resources.from_dict(e.data["cost"]) for e in builds), Resources())
    assert day.consumed == spent
    assert day.planet_of("P-0101").mine_level == 2 + len(builds)


def test_negative_miner_cost_is_rejected() -> None:
    scenario = load_scenario(FIXTURE)
    [miner] = [entry for entry in scenario.behaviours["archetypes"] if entry["archetype"] == "miner"]
    miner.update(rate=1, cost={"ferrite": -60})
    world = build_world(scenario)

    with pytest.raises(ValueError, match="miner cost cannot be negative"):
        behaviours.step(world)


def test_trader_trades_two_ways_within_12_ticks(day: World) -> None:
    # One open trade per pair at a time, so the nth return answers the nth outbound leg.
    outbound = missions(day, *TRADERS)
    inbound = missions(day, *reversed(TRADERS))
    completed = [e for e in outbound if e.tick <= day.tick - 12]
    assert completed and len(completed) <= len(inbound) <= len(outbound)
    for out, back in zip(outbound, inbound, strict=False):
        assert 0 < back.tick - out.tick <= 12
        assert back.tick >= out.data["arrive"]


def test_trader_skips_return_when_outbound_is_cancelled() -> None:
    scenario = load_scenario(FIXTURE)
    [trader] = [entry for entry in scenario.behaviours["archetypes"] if entry["archetype"] == "trader"]
    trader.update(rate=1, travel=[2, 2], return_within=2)
    sim = Simulator.from_scenario(scenario)
    sim.advance(1)

    [outbound] = missions(sim.world, *TRADERS)
    transport.cancel(sim.world, outbound.data["tx_id"])
    sim.advance(2)

    assert missions(sim.world, *reversed(TRADERS)) == []


def test_alliance_member_sends_ordinary_transfers(day: World) -> None:
    assert model.EVENT_TYPES == (
        "login",
        "build",
        "mission",
        "attack",
        "transfer",
        "chat",
        "report",
        "flag_changed",
        "gm_action",
    )
    assert "declared_transfer" not in model.LEDGER_KINDS
    for member in MEMBERS:
        sent = missions(day, member, LEADER)
        assert [e.tick for e in sent] == [36, 72, 108, 144]
        for event in sent:
            assert event.data["kind"] == "transport"
            assert day.ledger.get(event.data["tx_id"]).kind == "transfer"
    assert {e.type for e in day.events} <= set(model.EVENT_TYPES)


def test_household_pair_logs_in_together_from_one_ip(day: World) -> None:
    # The fixture turns core logins off, so every household login here comes from the household archetype.
    logins = [e for e in day.events if e.type == "login" and e.player_id in HOUSEHOLD]
    assert logins and {e.ip for e in logins} == {"192.0.2.50"}
    by_tick: dict[int, list[str]] = {}
    for event in logins:
        by_tick.setdefault(event.tick, []).append(event.player_id)
    assert all(sorted(members) == sorted(HOUSEHOLD) for members in by_tick.values())


def block(player_id: str, how: str) -> Callable[[World], None]:
    def apply(world: World) -> None:
        player = world.player(player_id)
        if how == "suspend":
            player.suspended = True
        elif how == "freeze":
            player.freeze = Freeze(set_tick=0, expires_tick=TICKS_PER_DAY + 1)
        else:
            player.attack_restricted_until = TICKS_PER_DAY + 1

    return apply


@pytest.mark.parametrize(
    ("player_id", "how"),
    [
        ("P-0101", "suspend"),
        (TRADERS[0], "freeze"),
        (RAIDER, "restrict"),
        (MEMBERS[0], "freeze"),
        (HOUSEHOLD[0], "suspend"),
    ],
    ids=["miner-suspended", "trader-frozen", "raider-restricted", "alliance-frozen", "household-suspended"],
)
def test_a_blocked_player_never_shifts_anyone_elses_schedule(player_id: str, how: str) -> None:
    reference = run_day()
    sim = Simulator.from_scenario(load_scenario(FIXTURE))
    block(player_id, how)(sim.world)
    sim.advance(TICKS_PER_DAY)
    blocked = sim.world

    def acts(world: World, actor: str) -> list[tuple]:
        return [(e.tick, e.type, e.target_id) for e in world.events if e.player_id == actor and e.type != "transfer"]

    assert acts(blocked, player_id) != acts(reference, player_id)
    assert blocked.rng.getstate() == reference.rng.getstate()
    # A trader's partner and a household's other member act in step with the blocked player, so they are excluded.
    linked = next((pair for pair in (TRADERS, HOUSEHOLD) if player_id in pair), (player_id,))
    unaffected = [p for p in reference.players if p not in linked]
    assert all(acts(blocked, p) == acts(reference, p) for p in unaffected)


def test_trader_travel_longer_than_the_return_window_is_rejected() -> None:
    scenario = load_scenario(FIXTURE)
    [trader] = [e for e in scenario.behaviours["archetypes"] if e["archetype"] == "trader"]
    trader.update(travel=[2, 14], return_within=12)
    world = build_world(scenario)
    with pytest.raises(ValueError, match="return_within"):
        behaviours.step(world)


@pytest.mark.parametrize("players", [TRADERS, TRADERS[::-1]], ids=["same-order", "reversed"])
def test_duplicate_trader_pairs_are_rejected_before_departure(players: tuple[str, str]) -> None:
    scenario = load_scenario(FIXTURE)
    [trader] = [entry for entry in scenario.behaviours["archetypes"] if entry["archetype"] == "trader"]
    trader["rate"] = 1
    scenario.behaviours["archetypes"].append({**trader, "players": list(players)})
    world = build_world(scenario)

    with pytest.raises(ValueError, match="Duplicate trader pair"):
        behaviours.step(world)

    assert not world.missions


def test_unknown_archetype_is_rejected() -> None:
    scenario = load_scenario(FIXTURE)
    scenario.behaviours = {"archetypes": [{"archetype": "pirate", "players": ["P-0101"]}]}
    world = build_world(scenario)
    with pytest.raises(ValueError, match="pirate"):
        behaviours.step(world)
