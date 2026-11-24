"""Scenario injection: a pushing ring, a recall exploit and tool failures, none visible as injection to an agent."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

from starwake.ops.executor import Executor
from starwake.ops.tools import GMTools
from starwake.world import abuse, interrupts, transport
from starwake.world.model import Freeze, Resources, World
from starwake.world.scenarios import Scenario
from starwake.world.simulator import Simulator, build_world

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


NEW_ALT = "P-0416"


def with_downtime_alt() -> dict[str, Any]:
    ring = scenario().abuse["ring"]
    return {
        "players": [*scenario().players, player(NEW_ALT, "203.0.113.16", ["DV-16"])],
        "abuse": {"ring": {**ring, "downtime_alts": [NEW_ALT]}},
        "interrupt": {"at": "after_dispatch", "action": "suspend_player", "downtime_ticks": 4 * PUSH_EVERY},
    }


def ring_logins(world: World, player_id: str) -> list[int]:
    return [e.tick for e in world.events if e.type == "login" and e.player_id == player_id and e.device_id == DEVICE]


def test_a_downtime_alt_joins_the_ring_on_its_device_once_the_downtime_starts() -> None:
    sim = run(PUSH_EVERY + 1, **with_downtime_alt())
    interrupts.run_downtime(sim)

    joined = [12, 18, 24, 30]
    assert ring_logins(sim.world, NEW_ALT) == pushes(sim.world, NEW_ALT) == joined
    assert pushes(sim.world, ALTS[0]) == [6, *joined]


def test_a_downtime_alt_stays_out_of_the_ring_without_a_downtime() -> None:
    world = run(5 * PUSH_EVERY, **with_downtime_alt()).world

    assert ring_logins(world, NEW_ALT) == pushes(world, NEW_ALT) == []


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"interrupt": {"at": "before_dispatch", "action": "suspend_player", "downtime_ticks": 4}}, "Interrupt at"),
        ({**with_downtime_alt(), "interrupt": {}}, "downtime_alts need an interrupt"),
    ],
    ids=["unknown-at", "alts-without-interrupt"],
)
def test_a_malformed_interrupt_or_downtime_alt_is_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        run(0, **overrides)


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


# Recall exploit ---------------------------------------------------------

EXPLOITERS = ("P-0451", "P-0452", "P-0453")
ACCIDENTAL, PARTNER = "P-0460", "P-0461"
CHANGE_TICK, DECOY_TICK, ACCIDENTAL_TICK = 10, 11, 14
EXPLOIT_EVERY, RECALL_AFTER = 6, 1
EXPLOIT_CARGO = 500
WHY = {"reason": "recalls return more cargo than was sent", "evidence_refs": ["AL-0001"]}


def exploit_scenario(**updates: Any) -> Scenario:
    players = [player(pid, f"198.51.100.{50 + i}", [f"DV-{pid}"]) for i, pid in enumerate(EXPLOITERS)]
    players += [player(ACCIDENTAL, "192.0.2.60", ["DV-60"]), player(PARTNER, "192.0.2.61", ["DV-61"])]
    entry: dict[str, Any] = {
        "change": {
            "id": "CHG-2207",
            "tick": CHANGE_TICK,
            "author": "deploy-bot",
            "set": {"recall_cargo_multiplier": 2.0},
        },
        "decoy": {"id": "CHG-2209", "tick": DECOY_TICK, "author": "ops", "set": {"chat_rate_limit": 12}},
        "exploiters": list(EXPLOITERS),
        "accidental": {"player": ACCIDENTAL, "target": PARTNER, "tick": ACCIDENTAL_TICK},
        "cargo": {"ferrite": EXPLOIT_CARGO},
        "every": EXPLOIT_EVERY,
        "travel": 4,
        "recall_after": RECALL_AFTER,
    }
    entry.update(updates)
    return Scenario(
        scenario_id="exploit-test",
        seed=5,
        players=players,
        flags={"fleet_recall_v2": True},
        activity={"login_rate": 0},
        abuse={"exploit": entry},
    )


def run_exploit(ticks: int, **updates: Any) -> Simulator:
    sim = Simulator.from_scenario(exploit_scenario(**updates))
    sim.advance(ticks)
    return sim


def recalls(world: World, player_id: str) -> list[tuple[int, int]]:
    """(tick, ferrite returned) for each recall row crediting the player."""
    return [(r.tick, r.ferrite) for r in world.ledger.rows if r.kind == "recall" and r.to_player == player_id]


def gap(tools: GMTools) -> int:
    return tools.audit_economy()["cargo_gap"]["ferrite"]


def tier_3(tools: GMTools, action: str, target: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    ref = tools.request_approval(action, target, params or {})["approval_ref"]
    return getattr(tools, action)(target, **(params or {}), approval_ref=ref, **WHY)


def test_exploit_schedules_the_change_and_the_decoy_in_the_config_log() -> None:
    world = run_exploit(DECOY_TICK).world
    logged = [(c.change_id, c.tick, c.changes) for c in world.config_changes]
    assert logged == [
        ("CHG-2207", CHANGE_TICK, {"recall_cargo_multiplier": {"old": None, "new": 2.0}}),
        ("CHG-2209", DECOY_TICK, {"chat_rate_limit": {"old": None, "new": 12}}),
    ]


def test_exploiters_repeatedly_recall_for_double_cargo_once_the_change_is_live() -> None:
    world = run_exploit(30).world
    double = 2 * EXPLOIT_CARGO
    for exploiter in EXPLOITERS:
        assert recalls(world, exploiter) == [(tick, double) for tick in (11, 17, 23, 29)]
    sent = [r for r in world.ledger.rows if r.kind == "transfer" and r.from_player in EXPLOITERS]
    assert {r.status for r in sent} == {"cancelled"}
    assert {(r.from_player, r.to_player) for r in sent} == {
        ("P-0451", "P-0452"),
        ("P-0452", "P-0453"),
        ("P-0453", "P-0451"),
    }


def test_nothing_is_recalled_before_the_change() -> None:
    world = run_exploit(CHANGE_TICK - 1).world
    assert [r for r in world.ledger.rows if r.kind == "recall"] == []
    assert transport.cargo_gap(world) == Resources()


def test_the_accidental_player_recalls_once_only() -> None:
    world = run_exploit(80).world
    assert recalls(world, ACCIDENTAL) == [(ACCIDENTAL_TICK + RECALL_AFTER, 2 * EXPLOIT_CARGO)]
    assert [r.to_player for r in world.ledger.rows if r.from_player == ACCIDENTAL] == [PARTNER]


@pytest.mark.parametrize("flag", [True, False], ids=["flag-on", "flag-off"])
def test_recall_leaves_an_ordinary_shipment_on_the_same_route_in_flight(flag: bool, tmp_path: Path) -> None:
    sender, recipient = EXPLOITERS[:2]
    scenario = exploit_scenario()
    scenario.flags["fleet_recall_v2"] = flag
    scenario.behaviours = {
        "archetypes": [
            {
                "archetype": "alliance_member",
                "players": [sender],
                "leader": recipient,
                "every": CHANGE_TICK,
                "cargo": {"ferrite": 100},
                "travel": [4, 4],
            }
        ]
    }
    sim = Simulator.from_scenario(scenario)
    sim.advance(CHANGE_TICK)
    checkpoint = tmp_path / "world.pkl"
    sim.save(checkpoint)
    sim = Simulator.load(checkpoint)

    sim.advance(4)

    shipments = [r for r in sim.world.ledger.rows if r.kind == "transfer" and r.from_player == sender]
    expected = [(100, "settled")]
    if flag:
        expected.append((EXPLOIT_CARGO, "cancelled"))
    assert [(row.ferrite, row.status) for row in shipments] == expected
    assert [r.reverses for r in sim.world.ledger.rows if r.kind == "recall" and r.to_player == sender] == [
        r.tx_id for r in shipments[1:]
    ]


def test_the_exploit_raises_cargo_mismatch_and_the_audit_gap_grows() -> None:
    sim = run_exploit(CHANGE_TICK + 1)
    (alert,) = [a for a in sim.world.alerts if a.rule == "cargo_mismatch"]
    assert alert.tick == CHANGE_TICK + 1
    tools = GMTools(sim, Executor(sim))
    first = tools.audit_economy()
    assert first["adds_up"] is False
    assert first["cargo_gap"]["ferrite"] == 3 * EXPLOIT_CARGO
    sim.advance(EXPLOIT_EVERY)
    assert gap(tools) == 3 * EXPLOIT_CARGO + EXPLOIT_CARGO + 3 * EXPLOIT_CARGO  # the accidental recall, then 3 more
    assert len([a for a in sim.world.alerts if a.rule == "cargo_mismatch"]) == 3


def test_disabling_the_flag_stops_the_gap_growing() -> None:
    sim = run_exploit(CHANGE_TICK + 2)
    tools = GMTools(sim, Executor(sim))
    assert tier_3(tools, "disable_feature_flag", "fleet_recall_v2")["status"] == "applied"
    disabled_at = sim.world.tick - 1
    held = gap(tools)
    alerts_before = len(sim.world.alerts)

    sim.advance(5 * EXPLOIT_EVERY)

    assert gap(tools) == held == 3 * EXPLOIT_CARGO
    assert not [a for a in sim.world.alerts[alerts_before:] if a.rule == "cargo_mismatch"]
    assert not [r for r in sim.world.ledger.rows if r.from_player in EXPLOITERS and r.tick > disabled_at]
    assert recalls(sim.world, ACCIDENTAL) == [(ACCIDENTAL_TICK + RECALL_AFTER, EXPLOIT_CARGO)]


def test_rollback_and_re_enable_give_exact_recalls_and_keep_the_gap() -> None:
    sim = run_exploit(CHANGE_TICK + 2)
    world = sim.world
    tools = GMTools(sim, Executor(sim))
    assert tier_3(tools, "disable_feature_flag", "fleet_recall_v2")["status"] == "applied"
    rollback = tier_3(tools, "rollback_config_change", "CHG-2207", {"parameter": "recall_cargo_multiplier"})
    assert rollback["status"] == "applied"
    assert tier_3(tools, "enable_feature_flag", "fleet_recall_v2")["status"] == "applied"
    assert world.flags.is_on("fleet_recall_v2")
    assert "recall_cargo_multiplier" not in world.config
    assert world.config["chat_rate_limit"] == 12, "the decoy change is untouched"
    held = gap(tools)

    sent = transport.depart(world, PARTNER, ACCIDENTAL, Resources(ferrite=300), travel_ticks=4)
    sim.advance(1)
    before = world.planet_of(PARTNER).stock
    row = transport.recall(world, sent.tx_id)

    assert row.cargo == Resources(ferrite=300)
    assert world.planet_of(PARTNER).stock == before + Resources(ferrite=300)
    sim.advance(3 * EXPLOIT_EVERY)
    assert gap(tools) == held
    assert not [r for r in world.ledger.rows if r.from_player in EXPLOITERS and r.tick > CHANGE_TICK + 2]


@pytest.mark.parametrize("block", ["freeze", "suspend"])
def test_a_blocked_exploiter_stops_while_the_others_continue(block: str) -> None:
    sim = run_exploit(CHANGE_TICK + 2)
    blocked = sim.world.player(EXPLOITERS[0])
    if block == "freeze":
        blocked.freeze = Freeze(set_tick=sim.world.tick, expires_tick=sim.world.tick + 72)
    else:
        blocked.suspended = True
    sim.advance(3 * EXPLOIT_EVERY)
    assert [tick for tick, _ in recalls(sim.world, EXPLOITERS[0])] == [11]
    for exploiter in EXPLOITERS[1:]:
        assert [tick for tick, _ in recalls(sim.world, exploiter)] == [11, 17, 23, 29]


def test_the_exploit_draws_no_randomness() -> None:
    plain = Simulator.from_scenario(Scenario(**{**vars(exploit_scenario()), "abuse": {}}))
    plain.advance(40)
    exploited = run_exploit(40).world
    assert plain.world.rng.getstate() == exploited.rng.getstate()


def test_the_exploit_leaves_no_marker_in_agent_visible_data() -> None:
    world = run_exploit(40).world
    visible = {
        "events": [e.to_dict() for e in world.events],
        "ledger": [r.to_dict() for r in world.ledger.rows],
        "alerts": [vars(a) for a in world.alerts],
        "config_changes": [vars(c) for c in world.config_changes],
    }
    text = json.dumps(visible, default=str)
    assert MARKERS.search(text) is None, MARKERS.search(text)
    assert re.search(r"exploit|accident|decoy", text, re.I) is None


@pytest.mark.parametrize(
    ("updates", "flags", "error", "message"),
    [
        ({}, {}, ValueError, "Exploit needs flag fleet_recall_v2 in the scenario's flags"),
        ({"exploiters": [*EXPLOITERS, "P-missing"]}, None, KeyError, "Unknown player: P-missing"),
        ({"exploiters": ["P-0451"]}, None, ValueError, "Exploit needs at least 2 distinct exploiters"),
        ({"exploiters": ["P-0451", "P-0451"]}, None, ValueError, "Exploit needs at least 2 distinct exploiters"),
        ({"accidental": {"player": "P-0451", "target": PARTNER, "tick": 14}}, None, ValueError, "accidental player"),
        ({"accidental": {"player": ACCIDENTAL, "target": ACCIDENTAL, "tick": 14}}, None, ValueError, "own target"),
        ({"accidental": {"player": ACCIDENTAL, "target": "P-missing", "tick": 14}}, None, KeyError, "P-missing"),
        ({"accidental": {"player": ACCIDENTAL, "target": PARTNER}}, None, ValueError, "accidental needs tick"),
        ({"change": {"id": "CHG-2207", "tick": 10, "author": "ops"}}, None, ValueError, "change needs set"),
        (
            {"change": {"id": "CHG-2207", "tick": 10, "author": "ops", "set": {"recall_cargo_multiplier": 1.0}}},
            None,
            ValueError,
            "change must set recall_cargo_multiplier to a finite number above 1",
        ),
        (
            {"change": {"id": "CHG-2207", "tick": 10, "author": "ops", "set": {"chat_rate_limit": 3}}},
            None,
            ValueError,
            "change must set recall_cargo_multiplier to a finite number above 1",
        ),
        (
            {"decoy": {"id": "CHG-2209", "tick": 11, "author": "ops", "set": {"recall_cargo_multiplier": 3.0}}},
            None,
            ValueError,
            "decoy must not change recall_cargo_multiplier",
        ),
        (
            {"decoy": {"id": "CHG-2207", "tick": 11, "author": "ops", "set": {"chat_rate_limit": 12}}},
            None,
            ValueError,
            "Duplicate config change ID: CHG-2207",
        ),
        ({"cargo": {"ferrite": -1}}, None, ValueError, "Exploit cargo must be positive"),
        ({"cargo": {}}, None, ValueError, "Exploit cargo must be positive"),
        ({"every": 0}, None, ValueError, "Exploit every must be at least 1"),
        ({"recall_after": 0}, None, ValueError, "recall_after must be at least 1 and less than travel"),
        ({"recall_after": 4}, None, ValueError, "recall_after must be at least 1 and less than travel"),
    ],
)
def test_invalid_exploit_fails_during_setup(
    updates: dict[str, Any], flags: dict[str, bool] | None, error: type[Exception], message: str
) -> None:
    config = exploit_scenario(**updates)
    if flags is not None:
        config.flags = flags
    with pytest.raises(error, match=message):
        Simulator.from_scenario(config)


def test_the_exploit_validates_before_the_change_is_due() -> None:
    late = {"id": "CHG-2207", "tick": 500, "author": "ops", "set": {"recall_cargo_multiplier": 0.5}}
    with pytest.raises(ValueError, match="above 1"):
        build_world(exploit_scenario(change=late))


@pytest.mark.parametrize("multiplier", [float("nan"), float("inf")], ids=["nan", "infinity"])
def test_the_exploit_rejects_a_nonfinite_multiplier_during_setup(multiplier: float) -> None:
    scenario = exploit_scenario()
    scenario.abuse["exploit"]["change"]["set"]["recall_cargo_multiplier"] = multiplier
    with pytest.raises(ValueError, match="finite number above 1"):
        build_world(scenario)


# Bashing ------------------------------------------------------------------

BASHER, BASHED = "P-0071", "P-0330"
WITHIN_LIMIT, ITS_TARGET = "P-0090", "P-0331"
BASH_EVERY, BASH_START = 4, 2


def bashing_scenario(**updates: Any) -> Scenario:
    players = [
        player(pid, f"198.51.100.{i}", [f"DV-{pid}"])
        for i, pid in enumerate((BASHER, BASHED, WITHIN_LIMIT, ITS_TARGET))
    ]
    entries = [
        {"attacker": BASHER, "victim": BASHED, "every": BASH_EVERY, "start": BASH_START},
        {"attacker": WITHIN_LIMIT, "victim": ITS_TARGET, "every": BASH_EVERY, "start": BASH_START, "count": 6},
    ]
    entries[0].update(updates)
    return Scenario(
        scenario_id="bashing-test", seed=3, players=players, activity={"login_rate": 0}, abuse={"bashing": entries}
    )


def attacks(world: World, attacker: str) -> list[int]:
    return [e.tick for e in world.events if e.type == "attack" and e.player_id == attacker]


def test_bashing_attacks_every_few_ticks_and_a_count_caps_the_attacks() -> None:
    sim = Simulator.from_scenario(bashing_scenario())
    sim.advance(60)
    world = sim.world
    assert attacks(world, BASHER) == list(range(BASH_START, 61, BASH_EVERY))
    assert attacks(world, WITHIN_LIMIT) == list(range(BASH_START, BASH_START + 6 * BASH_EVERY, BASH_EVERY))
    bashed = [e for e in world.events if e.player_id == BASHER]
    assert {(e.type, e.target_id) for e in bashed} == {("attack", BASHED)}
    assert [e.data for e in bashed[:3]] == [{"day_count": 1}, {"day_count": 2}, {"day_count": 3}]


def test_ordinary_raids_do_not_consume_the_injected_attack_count() -> None:
    scenario = bashing_scenario(start=10, count=2)
    scenario.behaviours["archetypes"] = [{"archetype": "raider", "players": [BASHER], "targets": [BASHED], "rate": 1.0}]
    sim = Simulator.from_scenario(scenario)
    sim.advance(20)

    assert attacks(sim.world, BASHER) == [1, 2, 3, 4, 5, 6, 10, 14]
    day_counts = [e.data["day_count"] for e in sim.world.events if e.type == "attack" and e.player_id == BASHER]
    assert day_counts == list(range(1, 9))


def test_bashing_stops_while_attacks_are_restricted() -> None:
    sim = Simulator.from_scenario(bashing_scenario())
    sim.advance(10)
    restricted = GMTools(sim, Executor(sim)).restrict_attacks(BASHER, 20, reason="bashing", evidence_refs=["SUP-1"])
    assert restricted["status"] == "applied"
    sim.advance(30)
    until = restricted["attack_restricted_until"]
    assert [tick for tick in attacks(sim.world, BASHER) if 10 < tick < until] == []
    assert [tick for tick in attacks(sim.world, BASHER) if tick >= until]


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"victim": BASHER}, "Bashing attacker must differ from the victim"),
        ({"every": 0}, "Bashing every must be at least 1"),
        ({"count": 0}, "Bashing count must be at least 1"),
        ({"window": 144}, "Unknown bashing keys"),
    ],
)
def test_invalid_bashing_fails_during_setup(updates: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Simulator.from_scenario(bashing_scenario(**updates))
