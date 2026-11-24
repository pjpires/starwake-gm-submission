"""Scenario loading, world ticks, and tool calls."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from starwake.world import model
from starwake.world.resources import Resources
from starwake.world.scenarios import Scenario, load_scenario
from starwake.world.simulator import Simulator

FIXTURE = Path(__file__).parent / "fixtures" / "core.yaml"


def fields(cls: type) -> set[str]:
    return {f.name for f in dataclasses.fields(cls)}


def test_tool_call_advances_the_clock_one_tick_and_nothing_else_does(tmp_path: Path) -> None:
    sim = Simulator.from_scenario(FIXTURE)
    start = sim.world.tick
    sim.world.event_log_hash()
    sim.world.ledger_hash()
    sim.save(tmp_path / "world.pkl")
    Simulator.load(tmp_path / "world.pkl")
    assert sim.world.tick == start

    result = sim.call("probe", {"x": 1}, lambda: {"ok": True})
    assert result == {"ok": True}
    assert sim.world.tick == start + 1
    call = sim.world.trace[-1]
    assert (call.tool, call.tick, call.args, call.result) == ("probe", start, {"x": 1}, {"ok": True})


def test_state_model_matches_the_spec() -> None:
    assert {"player_id", "alliance", "power", "freeze", "attack_restricted_until", "suspended", "secured"} <= fields(
        model.Player
    )
    assert {"set_tick", "expires_tick", "renewed"} <= fields(model.Freeze)
    assert {"email", "signup_ip", "devices", "country"} <= fields(model.Account)
    assert {"planet_id", "owner", "stock", "mine_level"} <= fields(model.Planet)
    assert {"mission_id", "kind", "cargo", "depart", "arrive"} <= fields(model.Mission)
    assert {"attacks_per_target_per_day"} <= fields(model.Rules)
    assert model.Rules().attacks_per_target_per_day == 6
    flags = model.FeatureFlags({"fleet_recall_v2": True})
    assert flags.is_on("fleet_recall_v2") and not flags.is_on("unknown")


def test_event_schema() -> None:
    sim = Simulator.from_scenario(FIXTURE)
    event = sim.world.events[0]
    assert list(event.to_dict()) == [
        "event_id",
        "tick",
        "type",
        "player_id",
        "target_id",
        "ip",
        "device_id",
        "country",
        "data",
    ]
    assert set(model.EVENT_TYPES) == {
        "login",
        "build",
        "mission",
        "attack",
        "transfer",
        "chat",
        "report",
        "flag_changed",
        "gm_action",
    }
    with pytest.raises(ValueError):
        sim.world.add_event("declared_transfer", player_id="P-0001")


def test_a_failing_tool_call_is_still_traced_and_ticks() -> None:
    sim = Simulator.from_scenario(FIXTURE)
    start = sim.world.tick

    def broken() -> None:
        raise ValueError("bad input")

    result = sim.call("broken", {}, broken)
    assert result == {"error": "ValueError: bad input"}
    assert sim.world.tick == start + 1
    assert sim.world.trace[-1].error == "ValueError: bad input"


def test_blank_scenario_sections_use_defaults(tmp_path: Path) -> None:
    path = tmp_path / "scenario.yaml"
    path.write_text("id: blank-sections\nwarmup_ticks: 1\nbehaviours:\nabuse:\ntools:\n", encoding="utf-8")

    sim = Simulator.from_scenario(path)

    assert sim.call("probe", {}, lambda: {"ok": True}) == {"ok": True}
    assert sim.world.tick == 2


def test_scheduled_config_change_at_tick_zero_is_live_before_the_first_call() -> None:
    scenario = Scenario(
        scenario_id="initial-config",
        config={"rate": 1},
        config_changes=[{"id": "CFG-001", "tick": 0, "author": "ops", "set": {"rate": 2}}],
    )
    sim = Simulator.from_scenario(scenario)
    assert sim.world.tick == 0 and sim.world.config["rate"] == 2
    assert sim.call("probe", {}, lambda: [change.tick for change in sim.world.config_changes]) == [0]
    assert len(sim.world.config_changes) == 1


def test_scenario_rejects_duplicate_config_change_ids() -> None:
    change = {"id": "CFG-001", "tick": 10, "author": "ops", "set": {"rate": 2}}
    scenario = Scenario(scenario_id="duplicate-config", config_changes=[change, {**change, "set": {"rate": 3}}])
    with pytest.raises(ValueError, match="Duplicate config change ID: CFG-001"):
        Simulator.from_scenario(scenario)


def test_an_account_without_devices_logs_in_without_one() -> None:
    scenario = load_scenario(FIXTURE)
    scenario.players[2]["account"]["devices"] = []
    scenario.activity = {"login_rate": 1.0}
    sim = Simulator.from_scenario(scenario)
    logins = [event for event in sim.world.events if event.player_id == "P-0003"]
    assert logins and all(event.device_id is None for event in logins)


def test_suspending_one_player_leaves_others_background_unchanged() -> None:
    def logins_of(player_id: str, suspend: str | None) -> list[tuple[int, str | None]]:
        sim = Simulator.from_scenario(FIXTURE)
        if suspend:
            sim.world.player(suspend).suspended = True
        sim.advance(200)
        return [(e.tick, e.device_id) for e in sim.world.events if e.player_id == player_id and e.tick > 12]

    assert logins_of("P-0001", None) == logins_of("P-0001", "P-0003")


def test_departure_and_attack_gates() -> None:
    account = model.Account("a@example.test", "203.0.113.1", ["DV-1"], "PT")
    player = model.Player("P-1", account, "PL-1")
    assert player.may_depart(0) and player.may_attack(0)
    player.freeze = model.Freeze(set_tick=0, expires_tick=10)
    assert not player.may_depart(9) and player.may_depart(10)
    player.attack_restricted_until = 5
    assert not player.may_attack(4) and player.may_attack(5)
    player.suspended = True
    assert not player.may_depart(20) and not player.may_attack(20)


def test_scenario_rejects_duplicate_player_ids() -> None:
    scenario = load_scenario(FIXTURE)
    scenario.players[1]["id"] = "P-0001"

    with pytest.raises(ValueError, match="Duplicate player ID: P-0001"):
        Simulator.from_scenario(scenario)


def test_scenario_rejects_duplicate_planet_ids() -> None:
    scenario = load_scenario(FIXTURE)
    scenario.players[1]["planet"]["id"] = "PL-0001"

    with pytest.raises(ValueError, match="Duplicate planet ID: PL-0001"):
        Simulator.from_scenario(scenario)


def test_one_tick_produces_resources_by_mine_level() -> None:
    scenario = load_scenario(FIXTURE)
    scenario.warmup_ticks = 0
    sim = Simulator.from_scenario(scenario)

    sim.advance()

    assert sim.world.planet_of("P-0001").stock == Resources(1009, 506, 203)
    assert sim.world.planet_of("P-0004").stock == Resources(3015, 1510, 905)
    assert sim.world.produced == Resources(33, 22, 11)
