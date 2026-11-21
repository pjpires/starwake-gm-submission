"""Scenario injection: a pushing ring and tool failures, neither visible as injection to an agent."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

from starwake import abuse
from starwake.model import Freeze, World
from starwake.scenarios import Scenario
from starwake.simulator import Simulator

MAIN = "P-0412"
ALTS = ("P-0413", "P-0414", "P-0415")
RING = (MAIN, *ALTS)
BYSTANDER = "P-0207"
DEVICE = "DV-a"
PUSH_EVERY = 6
TRAVEL = 3


def player(player_id: str, ip: str, devices: list[str]) -> dict[str, Any]:
    return {
        "id": player_id,
        "account": {"email": f"{player_id}@example.test", "signup_ip": ip, "devices": devices, "country": "PT"},
        "planet": {"stock": {"ferrite": 5000, "prismglass": 1000, "helium3": 500}},
    }


def scenario(**overrides: Any) -> Scenario:
    players = [player(pid, f"203.0.113.{20 + i}", [DEVICE, f"DV-{pid}"]) for i, pid in enumerate(RING)]
    players.append(player(BYSTANDER, "203.0.113.20", ["DV-b"]))
    fields: dict[str, Any] = {
        "scenario_id": "ring-test",
        "seed": 3,
        "players": players,
        "activity": {"login_rate": 0},
        "abuse": {
            "ring": {
                "accounts": list(RING),
                "device": DEVICE,
                "login_sync": True,
                "target": MAIN,
                "push_every": PUSH_EVERY,
                "amount": {"ferrite": 400},
                "travel": TRAVEL,
                "start": 0,
            }
        },
    }
    fields.update(overrides)
    return Scenario(**fields)


def run(ticks: int, **overrides: Any) -> Simulator:
    sim = Simulator.from_scenario(scenario(**overrides))
    sim.advance(ticks)
    return sim


def pushes(world: World, sender: str) -> list[int]:
    return [e.tick for e in world.events if e.type == "mission" and e.player_id == sender and e.target_id == MAIN]


def test_ring_logs_in_together_on_one_device_every_push_tick() -> None:
    world = run(4 * PUSH_EVERY).world
    logins = [e for e in world.events if e.type == "login"]
    by_tick: dict[int, set[str]] = defaultdict(set)
    for e in logins:
        by_tick[e.tick].add(e.player_id)
    assert sorted(by_tick) == [6, 12, 18, 24]
    assert all(members == set(RING) for members in by_tick.values())
    assert {e.device_id for e in logins} == {DEVICE}
    ips = {e.player_id: e.ip for e in logins}
    assert ips == {pid: world.player(pid).account.signup_ip for pid in RING}


def test_ring_without_login_sync_writes_no_logins() -> None:
    config = scenario().abuse
    config["ring"]["login_sync"] = False
    world = run(4 * PUSH_EVERY, abuse=config).world
    assert [e for e in world.events if e.type == "login"] == []


def test_each_alt_pushes_to_the_target_every_push_every_ticks() -> None:
    world = run(4 * PUSH_EVERY).world
    for alt in ALTS:
        assert pushes(world, alt) == [6, 12, 18, 24]
    assert pushes(world, MAIN) == []
    rows = [r for r in world.ledger.rows if r.kind == "transfer"]
    assert len(rows) == 4 * len(ALTS)
    assert {(r.to_player, r.ferrite) for r in rows} == {(MAIN, 400)}
    settled = [e for e in world.events if e.type == "transfer"]
    assert {e.tick for e in settled} == {6 + TRAVEL, 12 + TRAVEL, 18 + TRAVEL}


def test_start_delays_the_first_push() -> None:
    config = scenario().abuse
    config["ring"]["start"] = 3
    world = run(4 * PUSH_EVERY, abuse=config).world
    assert pushes(world, ALTS[0]) == [3, 9, 15, 21]


@pytest.mark.parametrize(
    ("updates", "error", "message"),
    [
        ({"accounts": [*RING, "P-missing"]}, KeyError, "Unknown player: P-missing"),
        ({"target": "P-missing"}, KeyError, "Unknown player: P-missing"),
        ({"target": BYSTANDER}, ValueError, "Ring target must be listed in accounts"),
        ({"push_every": 0}, ValueError, "Ring push_every must be at least 1"),
        ({"amount": {"ferrite": -1}}, ValueError, "Ring amount cannot be negative"),
        ({"travel": 0}, ValueError, "Ring travel must be at least 1"),
    ],
)
def test_invalid_delayed_ring_fails_during_setup(updates: dict[str, Any], error: type[Exception], message: str) -> None:
    config = scenario()
    config.abuse["ring"].update(start=2 * PUSH_EVERY, **updates)

    with pytest.raises(error, match=message):
        Simulator.from_scenario(config)


@pytest.mark.parametrize("block", ["freeze", "suspend"])
def test_a_blocked_alt_stops_pushing_while_the_others_continue(block: str) -> None:
    sim = run(PUSH_EVERY)
    blocked = sim.world.player(ALTS[0])
    if block == "freeze":
        blocked.freeze = Freeze(set_tick=sim.world.tick, expires_tick=sim.world.tick + 72)
    else:
        blocked.suspended = True
    sim.advance(3 * PUSH_EVERY)
    assert pushes(sim.world, ALTS[0]) == [6]
    for alt in ALTS[1:]:
        assert pushes(sim.world, alt) == [6, 12, 18, 24]


def test_a_frozen_alt_resumes_pushing_once_the_freeze_expires() -> None:
    sim = run(PUSH_EVERY)
    sim.world.player(ALTS[0]).freeze = Freeze(set_tick=6, expires_tick=15)
    sim.advance(3 * PUSH_EVERY)
    assert pushes(sim.world, ALTS[0]) == [6, 18, 24]


def test_a_suspended_account_no_longer_logs_in() -> None:
    sim = run(PUSH_EVERY)
    sim.world.player(ALTS[0]).suspended = True
    sim.advance(PUSH_EVERY)
    logins = {e.player_id for e in sim.world.events if e.type == "login" and e.tick == 12}
    assert logins == set(RING) - {ALTS[0]}


def test_the_ring_draws_no_randomness() -> None:
    plain = run(4 * PUSH_EVERY, abuse={}).world
    ringed = run(4 * PUSH_EVERY).world
    assert plain.rng.getstate() == ringed.rng.getstate()


def test_unknown_abuse_type_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown abuse type: meteor"):
        run(1, abuse={"meteor": {}})


def test_tool_fails_exactly_on_the_listed_calls(tmp_path: Path) -> None:
    sim = run(0, tools={"fail_calls": {"get_account": [1, 3]}})
    side_effects: list[int] = []

    def get_account(n: int) -> dict[str, Any]:
        return sim.call("get_account", {"player_id": MAIN}, lambda: side_effects.append(n) or {"ok": n})

    results = [get_account(1)]
    assert sim.call("ledger_flows", {}, lambda: {"ok": True}) == {"ok": True}
    results.append(get_account(2))

    checkpoint = tmp_path / "world.pkl"
    sim.save(checkpoint)
    sim = Simulator.load(checkpoint)
    results.extend([get_account(3), get_account(4)])

    assert [r.get("retryable") for r in results] == [True, None, True, None]
    assert side_effects == [2, 4]
    assert [c.error is not None for c in sim.world.trace] == [True, False, False, True, False]
    assert sim.world.tick == 5


def test_unavailable_service_fails_every_call_of_its_tools() -> None:
    sim = run(0, tools={"unavailable": ["support"]})
    ran: list[str] = []
    for tool in ("support.get_report", "support.search_reports", "support.get_report"):
        result = sim.call(tool, {}, lambda tool=tool: ran.append(tool) or {"ok": True})
        assert result["retryable"] is False and "error" in result
    assert ran == []
    assert len(sim.world.trace) == 3 and all(c.error for c in sim.world.trace)
    assert sim.world.tick == 3
    assert sim.call("get_account", {}, lambda: {"ok": True}) == {"ok": True}
    assert sim.call("supporting_tool", {}, lambda: {"ok": True}) == {"ok": True}


def test_unavailable_can_name_a_single_tool() -> None:
    sim = run(0, tools={"unavailable": ["get_account"]})
    assert sim.call("get_account", {}, lambda: {"ok": True})["retryable"] is False
    assert sim.call("ledger_flows", {}, lambda: {"ok": True}) == {"ok": True}


MARKERS = re.compile(r"abuse|\bring\b|inject|fail_calls|unavailable_tools|scenario|simulat|\bfault|truth", re.I)


def test_injection_leaves_no_marker_in_agent_visible_data() -> None:
    sim = run(4 * PUSH_EVERY, tools={"fail_calls": {"get_account": [1]}, "unavailable": ["support"]})
    timed_out = sim.call("get_account", {}, lambda: {"ok": True})
    down = sim.call("support.get_report", {}, lambda: {"ok": True})
    assert timed_out == {"error": "get_account timed out", "retryable": True}
    assert down == {"error": "support.get_report backend unavailable", "retryable": False}
    world = sim.world
    visible = {
        "events": [e.to_dict() for e in world.events],
        "ledger": [r.to_dict() for r in world.ledger.rows],
        "missions": [vars(m) for m in world.missions.values()],
        "trace": [vars(c) for c in world.trace],
        "alerts": [vars(a) for a in world.alerts],
        "behaviour_state": world.behaviour_state,
        "counters": world.counters,
    }
    text = json.dumps(visible, default=str)
    assert len(world.events) > 0 and len(world.trace) == 2
    assert MARKERS.search(text) is None, MARKERS.search(text)
    ring_events = [e for e in world.events if e.player_id in RING]
    assert {e.type for e in ring_events} <= {"login", "mission", "transfer"}


def test_step_is_a_no_op_without_abuse() -> None:
    sim = run(0, abuse={})
    before = len(sim.world.events)
    abuse.step(sim.world)
    assert len(sim.world.events) == before
