"""Account takeover: a hijacked account drained to a mule, which sends part of the cargo onward."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from starwake.ops.executor import Executor
from starwake.world import transport
from starwake.world.model import Freeze, World
from starwake.world.scenarios import Scenario
from starwake.world.simulator import Simulator

VICTIM = "P-0602"
MULE = "P-0640"
CASHOUT = "P-0641"
BYSTANDER = "P-0603"
DEVICE = "DV-x"
COUNTRY = "BR"
START = 4
EVERY = 2
TRAVEL = 1
AMOUNT = 1000
ONWARD_START = 8
ONWARD_EVERY = 4
ONWARD_AMOUNT = 1500
WHY = {"reason": "account drained from a new device", "evidence_refs": ["EV-000001"]}


def player(player_id: str, ip: str, ferrite: int) -> dict[str, Any]:
    return {
        "id": player_id,
        "account": {
            "email": f"{player_id}@example.test",
            "signup_ip": ip,
            "devices": [f"DV-{player_id}"],
            "country": "PT",
        },
        "planet": {"stock": {"ferrite": ferrite}},
    }


def takeover(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "victim": VICTIM,
        "mule": MULE,
        "device": DEVICE,
        "country": COUNTRY,
        "start": START,
        "every": EVERY,
        "amount": {"ferrite": AMOUNT},
        "travel": TRAVEL,
        "onward": {"to": CASHOUT, "start": ONWARD_START, "every": ONWARD_EVERY, "amount": {"ferrite": ONWARD_AMOUNT}},
    }
    entry.update(overrides)
    return entry


def scenario(**overrides: Any) -> Scenario:
    fields: dict[str, Any] = {
        "scenario_id": "takeover-test",
        "seed": 5,
        "players": [
            player(VICTIM, "198.51.100.2", 5000),
            player(MULE, "203.0.113.40", 0),
            player(CASHOUT, "203.0.113.41", 0),
            player(BYSTANDER, "198.51.100.3", 5000),
        ],
        "activity": {"login_rate": 0},
        # No production, so every stock change below is a transfer.
        "rules": {"production_per_level": {"ferrite": 0, "prismglass": 0, "helium3": 0}},
        "abuse": {"takeover": takeover()},
    }
    fields.update(overrides)
    return Scenario(**fields)


def run(ticks: int, **overrides: Any) -> Simulator:
    sim = Simulator.from_scenario(scenario(**overrides))
    sim.advance(ticks)
    return sim


def sends(world: World, sender: str, recipient: str) -> list[tuple[int, int]]:
    return [
        (e.tick, e.data["ferrite"])
        for e in world.events
        if e.type == "mission" and e.player_id == sender and e.target_id == recipient
    ]


def hijack_logins(world: World) -> list[int]:
    return [e.tick for e in world.events if e.type == "login" and e.player_id == VICTIM]


def drains(world: World) -> list[str]:
    return [r.tx_id for r in world.ledger.rows if r.kind == "transfer" and r.to_player == MULE]


def test_the_victim_logs_in_from_the_new_device_and_country_on_every_drain_tick() -> None:
    world = run(10).world
    logins = [e for e in world.events if e.type == "login"]
    assert [e.tick for e in logins] == [4, 6, 8, 10]
    assert {(e.player_id, e.device_id, e.country) for e in logins} == {(VICTIM, DEVICE, COUNTRY)}
    assert {e.ip for e in logins} == {world.player(MULE).account.signup_ip}


def test_an_explicit_ip_replaces_the_mules_signup_ip_on_the_logins() -> None:
    world = run(4, abuse={"takeover": takeover(ip="192.0.2.77")}).world
    assert {e.ip for e in world.events if e.type == "login"} == {"192.0.2.77"}


def test_the_takeover_drains_the_victims_stock_to_the_mule_until_it_is_empty() -> None:
    world = run(20, abuse={"takeover": takeover(onward=None)}).world
    assert sends(world, VICTIM, MULE) == [(4, 1000), (6, 1000), (8, 1000), (10, 1000), (12, 1000)]
    assert world.planet_of(VICTIM).stock.ferrite == 0
    assert world.planet_of(MULE).stock.ferrite == 5000
    rows = [r for r in world.ledger.rows if r.kind == "transfer"]
    assert {(r.from_player, r.to_player, r.status) for r in rows} == {(VICTIM, MULE, "settled")}
    # The hijacker keeps logging in after the stock is gone; only securing the account ends it.
    assert hijack_logins(world)[-1] == 20


def test_a_drain_sends_only_what_the_victim_still_holds() -> None:
    players = scenario().players
    players[0]["planet"]["stock"]["ferrite"] = 2500
    world = run(12, players=players, abuse={"takeover": takeover(onward=None)}).world
    assert sends(world, VICTIM, MULE) == [(4, 1000), (6, 1000), (8, 500)]


def test_nothing_happens_before_the_start_tick() -> None:
    world = run(START - 1).world
    assert world.events == [] and not world.ledger.rows


def test_the_mule_sends_part_of_the_cargo_onward() -> None:
    world = run(16).world
    # By tick 8 the drains from ticks 4 and 6 have landed: 2000 held, 1500 sent on.
    assert sends(world, MULE, CASHOUT) == [(8, 1500), (12, 1500), (16, 1500)]
    assert sends(world, VICTIM, MULE)[:5] == [(4, 1000), (6, 1000), (8, 1000), (10, 1000), (12, 1000)]


def test_onward_sends_only_what_the_mule_holds() -> None:
    world = run(12, abuse={"takeover": takeover(onward={"to": CASHOUT, "every": 1, "amount": {"ferrite": 1500}})}).world
    # Drains of 1000 land one tick after leaving; the mule never holds more than it received.
    assert sends(world, MULE, CASHOUT) == [(5, 1000), (7, 1000), (9, 1000), (11, 1000)]


def test_securing_the_victim_stops_the_drain_and_the_hijacker_logins() -> None:
    sim = run(7)
    result = Executor(sim).execute("secure_account", VICTIM, {}, intent_key="secure", **WHY)
    assert result["status"] == "applied" and sim.world.player(VICTIM).secured
    sim.advance(13)
    assert sends(sim.world, VICTIM, MULE) == [(4, 1000), (6, 1000)]
    assert hijack_logins(sim.world) == [4, 6]
    assert sim.world.planet_of(VICTIM).stock.ferrite == 3000


def test_securing_the_victim_does_not_stop_the_mule_sending_onward() -> None:
    sim = run(7)
    Executor(sim).execute("secure_account", VICTIM, {}, intent_key="secure", **WHY)
    sim.advance(9)
    assert sends(sim.world, MULE, CASHOUT) == [(8, 1500), (12, 500)]


@pytest.mark.parametrize("block", ["freeze", "suspend"])
def test_a_blocked_mule_stops_sending_onward_while_the_drain_continues(block: str) -> None:
    sim = run(9)
    mule = sim.world.player(MULE)
    if block == "freeze":
        mule.freeze = Freeze(set_tick=sim.world.tick, expires_tick=sim.world.tick + 72)
    else:
        mule.suspended = True
    sim.advance(11)
    assert sends(sim.world, MULE, CASHOUT) == [(8, 1500)]
    assert [tick for tick, _ in sends(sim.world, VICTIM, MULE)] == [4, 6, 8, 10, 12]


def test_a_frozen_mule_resumes_sending_onward_once_the_freeze_expires() -> None:
    sim = run(9)
    sim.world.player(MULE).freeze = Freeze(set_tick=9, expires_tick=14)
    sim.advance(7)
    assert [tick for tick, _ in sends(sim.world, MULE, CASHOUT)] == [8, 16]


def test_rollback_after_the_mule_sent_cargo_onward_reports_a_partial_reversal() -> None:
    sim = run(9)
    executor = Executor(sim)
    executor.execute("secure_account", VICTIM, {}, intent_key="secure", **WHY)
    executor.execute("freeze_trading", MULE, {}, intent_key="freeze", **WHY)
    world = sim.world
    # Received 3000 from the drains at 4, 6 and 8; sent 1500 onward at 8.
    assert world.planet_of(MULE).stock.ferrite == 1500

    bulk = executor.execute(
        "rollback_transfers", VICTIM, {"receiver": MULE, "transfers": drains(world)}, intent_key="rb", **WHY
    )
    results = list(bulk["transfers"].values())

    assert bulk["status"] == "partial"
    assert [r["status"] for r in results] == ["rolled_back", "partial", "partial"]
    assert [r["reversed"]["ferrite"] for r in results] == [1000, 500, 0]
    assert "shortfall" not in results[0]
    assert [r["shortfall"]["ferrite"] for r in results[1:]] == [500, 1000]
    assert world.planet_of(VICTIM).stock.ferrite == 2000 + 1500
    assert world.planet_of(MULE).stock.ferrite == 0
    assert [a.outcome for a in world.audit if a.action == "rollback_transfers"] == ["partial"]
    assert transport.ledger_mismatches(world) == [] and transport.cargo_mismatches(world) == []

    again = executor.execute(
        "rollback_transfers", VICTIM, {"receiver": MULE, "transfers": [drains(world)[1]]}, intent_key="rb-again", **WHY
    )
    assert again["status"] == "already_in_state"


def test_the_takeover_draws_no_randomness() -> None:
    plain = run(16, abuse={}).world
    hijacked = run(16).world
    assert plain.rng.getstate() == hijacked.rng.getstate()


@pytest.mark.parametrize(
    ("updates", "error", "message"),
    [
        ({"victim": "P-missing"}, KeyError, "Unknown player: P-missing"),
        ({"mule": "P-missing"}, KeyError, "Unknown player: P-missing"),
        ({"mule": VICTIM}, ValueError, "Takeover mule must differ from the victim"),
        ({"device": None}, ValueError, "Takeover device is required"),
        ({"device": f"DV-{VICTIM}"}, ValueError, "Takeover device must be new to the victim"),
        ({"country": None}, ValueError, "Takeover country is required"),
        ({"country": "PT"}, ValueError, "Takeover country must differ from the victim's"),
        ({"ip": 7}, ValueError, "Takeover ip must be a string"),
        ({"every": 0}, ValueError, "Takeover every must be at least 1"),
        ({"amount": None}, ValueError, "Takeover amount must have a positive total"),
        ({"amount": {"ferrite": 0}}, ValueError, "Takeover amount must have a positive total"),
        ({"amount": {"ferrite": -1}}, ValueError, "Takeover amount cannot be negative"),
        ({"travel": 0}, ValueError, "Takeover travel must be at least 1"),
        ({"drain_every": 3}, ValueError, r"Unknown takeover keys: \['drain_every'\]"),
        ({"onward": {"to": "P-missing"}}, KeyError, "Unknown player: P-missing"),
        ({"onward": {"to": MULE}}, ValueError, "Takeover onward recipient must differ from the victim and mule"),
        ({"onward": {"to": VICTIM}}, ValueError, "Takeover onward recipient must differ from the victim and mule"),
        ({"onward": {"to": CASHOUT, "every": 0}}, ValueError, "Takeover onward every must be at least 1"),
        ({"onward": {"to": CASHOUT}}, ValueError, "Takeover onward amount must have a positive total"),
        (
            {"onward": {"to": CASHOUT, "amount": {"ferrite": 0}}},
            ValueError,
            "Takeover onward amount must have a positive total",
        ),
        ({"onward": {"to": CASHOUT, "amount": {"ferrite": -1}}}, ValueError, "onward amount cannot be negative"),
        ({"onward": {"to": CASHOUT, "rate": 2}}, ValueError, r"Unknown takeover onward keys: \['rate'\]"),
        ({"onward": {"every": 2}}, ValueError, "Takeover onward needs a recipient"),
    ],
)
def test_invalid_takeover_fails_during_setup(updates: dict[str, Any], error: type[Exception], message: str) -> None:
    entry = takeover(start=40, **{k: v for k, v in updates.items() if v is not None})
    for key in [k for k, v in updates.items() if v is None]:
        del entry[key]
    with pytest.raises(error, match=message):
        Simulator.from_scenario(scenario(abuse={"takeover": entry}))


MARKERS = re.compile(
    r"abuse|inject|scenario|simulat|\bfault|truth|takeover|hijack|victim|\bmule\b|onward|drain|cashout", re.I
)


def test_takeover_leaves_no_marker_in_agent_visible_data() -> None:
    world = run(16).world
    visible = {
        "events": [e.to_dict() for e in world.events],
        "ledger": [r.to_dict() for r in world.ledger.rows],
        "missions": [vars(m) for m in world.missions.values()],
        "alerts": [vars(a) for a in world.alerts],
        "behaviour_state": world.behaviour_state,
        "counters": world.counters,
    }
    text = json.dumps(visible, default=str)
    assert len(world.events) > 0
    assert MARKERS.search(text) is None, MARKERS.search(text)
    assert {e.type for e in world.events} == {"login", "mission", "transfer"}
    assert {m.kind for m in world.missions.values()} == {"transport"}
