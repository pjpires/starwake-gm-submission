"""Cargo mismatch and transfer flow alerts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from starwake.ops.executor import Executor
from starwake.ops.tools import GMTools
from starwake.world import simulator, transport
from starwake.world.ledger import LedgerRow
from starwake.world.model import Alert, Mission, Report, Resources, World
from starwake.world.scenarios import Scenario, load_scenario
from starwake.world.simulator import Simulator, build_world

FIXTURE = Path(__file__).parent / "fixtures" / "flow_ring.yaml"
QUIET = ("P-0001", "P-0002", "P-0003", "P-0004", "P-0005", "P-0006")


def quiet_world(rules: dict[str, Any] | None = None) -> Simulator:
    players = [
        {
            "id": pid,
            "account": {"email": f"{pid}@example.test", "signup_ip": f"203.0.113.{i}", "devices": [], "country": "PT"},
            "planet": {"stock": {"ferrite": 5000}},
        }
        for i, pid in enumerate(QUIET)
    ]
    scenario = Scenario(scenario_id="quiet", players=players, activity={"login_rate": 0}, rules=rules or {})
    return Simulator.from_scenario(scenario)


def send(world: World, sender: str, recipient: str, ferrite: int) -> Mission:
    sent = transport.depart(world, sender, recipient, Resources(ferrite=ferrite), travel_ticks=1)
    assert not isinstance(sent, transport.Refusal)
    return sent


def keys(world: World) -> set[str]:
    return {f"{alert.rule}/{alert.subject}" for alert in world.alerts if alert.state == "open"}


def flow_alerts(world: World) -> list[Alert]:
    return [alert for alert in world.alerts if alert.rule.startswith("transfer_")]


# Cargo audit ------------------------------------------------------------


def corrupt_at(monkeypatch: pytest.MonkeyPatch, tick: int, corrupt) -> None:
    def phase(world: World) -> None:
        if world.tick == tick:
            corrupt(world)

    monkeypatch.setattr(simulator, "PHASES", (phase, *simulator.PHASES))


def test_cargo_mismatch_alerts_on_the_tick_it_happens(monkeypatch: pytest.MonkeyPatch) -> None:
    def dupe(world: World) -> None:
        planet = world.planet_of("P-0001")
        planet.stock = planet.stock + Resources(ferrite=1000)

    corrupt_at(monkeypatch, 5, dupe)
    sim = quiet_world()
    sim.advance(10)

    alerts = [a for a in sim.world.alerts if a.rule == "cargo_mismatch"]
    assert len(alerts) == 1
    assert alerts[0].tick == 5
    assert alerts[0].subject == "economy"
    assert alerts[0].alert_id == "AL-0001"
    assert any(text.startswith("cargo:") for text in alerts[0].data["mismatches"])


def test_ledger_mismatch_alerts_on_the_tick_it_happens(monkeypatch: pytest.MonkeyPatch) -> None:
    def orphan_reversal(world: World) -> None:
        # The ledger refuses a reversal of anything but an existing transfer, so plant the corrupt row directly.
        ledger = world.ledger
        row = LedgerRow(
            tx_id=f"TX-{len(ledger) + 1:06d}",
            tick=world.tick,
            kind="cancel",
            status="settled",
            from_player="P-0001",
            to_player="P-0002",
            ferrite=0,
            prismglass=0,
            helium3=0,
            reverses="TX-999999",
        )
        ledger._index[row.tx_id] = len(ledger)
        ledger._rows.append(row)

    corrupt_at(monkeypatch, 3, orphan_reversal)
    sim = quiet_world()
    sim.advance(4)

    (alert,) = [a for a in sim.world.alerts if a.rule == "cargo_mismatch"]
    assert alert.tick == 3
    assert any("TX-999999" in text for text in alert.data["mismatches"])


def test_each_new_mismatch_raises_its_own_alert(monkeypatch: pytest.MonkeyPatch) -> None:
    def dupe(world: World) -> None:
        if world.tick in (5, 8):
            planet = world.planet_of("P-0001")
            planet.stock = planet.stock + Resources(ferrite=1000)

    monkeypatch.setattr(simulator, "PHASES", (dupe, *simulator.PHASES))
    sim = quiet_world()
    send(sim.world, "P-0002", "P-0003", 100)  # traffic and production keep moving while the gap stays put
    sim.advance(12)

    alerts = [a for a in sim.world.alerts if a.rule == "cargo_mismatch"]
    assert [a.tick for a in alerts] == [5, 8]


@pytest.mark.parametrize(("flag", "alerts"), [(True, 1), (False, 0)])
def test_a_recall_that_returns_more_than_was_sent_raises_cargo_mismatch(
    monkeypatch: pytest.MonkeyPatch, flag: bool, alerts: int
) -> None:
    sim = quiet_world()
    sim.world.flags.set("fleet_recall_v2", flag)
    sim.world.config["recall_cargo_multiplier"] = 2.0
    sent = transport.depart(sim.world, "P-0001", "P-0002", Resources(ferrite=500), travel_ticks=6)
    corrupt_at(monkeypatch, 3, lambda world: transport.recall(world, sent.tx_id))
    sim.advance(6)

    raised = [a for a in sim.world.alerts if a.rule == "cargo_mismatch"]
    assert len(raised) == alerts
    if flag:
        assert raised[0].tick == 3
        assert any(text.startswith("cargo:") for text in raised[0].data["mismatches"])
        assert transport.cargo_gap(sim.world) == Resources(ferrite=500)


def test_organic_play_raises_no_cargo_mismatch_alert() -> None:
    sim = Simulator.from_scenario(FIXTURE)
    sim.advance(60)
    assert not [a for a in sim.world.alerts if a.rule == "cargo_mismatch"]


def test_missing_mission_alerts_without_stopping_the_tick(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sim = quiet_world()
    sim.snapshot_path = tmp_path / "world.pkl"
    lost = send(sim.world, "P-0001", "P-0002", 2000)
    send(sim.world, "P-0003", "P-0004", 2000)

    def lose_mission(world: World) -> None:
        if world.tick == 1:
            del world.missions[lost.mission_id]

    phases = simulator.PHASES
    monkeypatch.setattr(simulator, "PHASES", (*phases[:-1], lose_mission, phases[-1]))
    sim.call("probe", {}, lambda: None)
    sim.advance(1)
    (alert,) = [a for a in sim.world.alerts if a.rule == "cargo_mismatch"]
    assert alert.tick == 1
    assert alert.data["mismatches"] == [f"ledger: {lost.tx_id} references missing mission {lost.mission_id}"]
    assert transport.ledger_mismatches(sim.world) == alert.data["mismatches"]
    saved = Simulator.load(sim.snapshot_path).world
    assert saved.tick == 1
    assert keys(saved) == {"cargo_mismatch/economy", "transfer_outflow_high/P-0003", "transfer_inflow_high/P-0004"}


# Flow -------------------------------------------------------------------


def two_trades_and_a_push(push: int) -> World:
    # Six players: |net| is 100 for four traders and `push` for the pair, so the median is 100.
    sim = quiet_world(rules={"flow_baseline_floor": 10})
    world = sim.world
    send(world, "P-0002", "P-0003", 100)
    send(world, "P-0004", "P-0005", 100)
    send(world, "P-0006", "P-0001", push)
    sim.advance(1)
    return world


def test_flow_alerts_fire_at_four_times_the_median() -> None:
    world = two_trades_and_a_push(400)
    assert keys(world) == {"transfer_inflow_high/P-0001", "transfer_outflow_high/P-0006"}
    inflow = next(a for a in world.alerts if a.rule == "transfer_inflow_high")
    assert inflow.data["median"] == 100
    assert inflow.data["threshold"] == 400
    assert inflow.data["net"] == 400


def test_flow_below_four_times_the_median_does_not_alert() -> None:
    assert not flow_alerts(two_trades_and_a_push(399))


@pytest.mark.parametrize(("amount", "alerts"), [(999, False), (1000, True)])
def test_quiet_world_uses_the_floor_not_a_zero_median(amount: int, alerts: bool) -> None:
    # Four of six players idle: the median is 0, so a floor of 250 sets the threshold at 1000.
    sim = quiet_world(rules={"flow_baseline_floor": 250})
    send(sim.world, "P-0001", "P-0002", amount)
    sim.advance(1)
    expected = {"transfer_inflow_high/P-0002", "transfer_outflow_high/P-0001"} if alerts else set()
    assert keys(sim.world) == expected


@pytest.mark.parametrize("rule", ["flow_baseline_floor", "flow_alert_multiplier", "flow_window_ticks"])
@pytest.mark.parametrize("value", ["0", ".nan", "1.5", "true"])
def test_flow_rules_require_positive_integers_at_load(tmp_path: Path, rule: str, value: str) -> None:
    path = tmp_path / "scenario.yaml"
    path.write_text(f"id: invalid-rules\nrules:\n  {rule}: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"{rule} must be a positive integer"):
        Simulator.from_scenario(path)


@pytest.mark.parametrize("status", ["pending", "cancelled", "rolled_back"])
def test_pending_cancelled_and_fully_rolled_back_transfers_do_not_count(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    # One 2000 transfer among six players: counted, it would clear the floor's threshold of 1000.
    def roll_back_on_arrival(world: World) -> None:
        for row in world.ledger.rows:
            if row.kind == "transfer" and row.status == "settled":
                transport.rollback_transfer(world, row.tx_id)

    if status == "rolled_back":
        phases = simulator.PHASES
        monkeypatch.setattr(simulator, "PHASES", (*phases[:-1], roll_back_on_arrival, phases[-1]))
    sim = quiet_world()
    world = sim.world
    sent = transport.depart(world, "P-0001", "P-0002", Resources(ferrite=2000), 50 if status == "pending" else 1)
    if status == "cancelled":
        transport.cancel(world, sent.tx_id)
    sim.advance(3)

    assert world.ledger.get(sent.tx_id).status == status
    assert not flow_alerts(world)


def test_alerts_and_ledger_flows_count_only_the_unreturned_cargo(monkeypatch: pytest.MonkeyPatch) -> None:
    sim = quiet_world(rules={"flow_window_ticks": 1, "flow_baseline_floor": 10})
    sent = send(sim.world, "P-0001", "P-0002", 100)

    def roll_back_on_arrival(world: World) -> None:
        recipient = world.planet_of("P-0002")
        send(world, "P-0002", "P-0003", recipient.stock.ferrite - 26)
        result = transport.rollback_transfer(world, sent.tx_id)
        assert result["status"] == "partial" and result["reversed"]["ferrite"] == 26

    phases = simulator.PHASES
    with monkeypatch.context() as patch:
        patch.setattr(simulator, "PHASES", (*phases[:-1], roll_back_on_arrival, phases[-1]))
        sim.advance(1)

    assert keys(sim.world) == {"transfer_outflow_high/P-0001", "transfer_inflow_high/P-0002"}
    assert {alert.subject: alert.data["net"] for alert in flow_alerts(sim.world)} == {"P-0001": -74, "P-0002": 74}
    assert all(alert.data["tx_ids"] == [sent.tx_id] for alert in flow_alerts(sim.world))

    tools = GMTools(sim, Executor(sim))
    flows = tools.ledger_flows("P-0002", from_tick=0, to_tick=0)
    (counterpart,) = flows["counterparts"]
    assert flows["net"] == counterpart["received"] == 74
    # Partly reversed, so its remaining cargo still counts.
    assert [(r["tx_id"], r["status"], r["counted"]) for r in counterpart["transfers"]] == [
        (sent.tx_id, "rolled_back", True)
    ]


def test_round_trip_alerts_on_net_not_gross() -> None:
    sim = quiet_world()
    send(sim.world, "P-0001", "P-0002", 2000)
    send(sim.world, "P-0002", "P-0001", 1900)
    sim.advance(1)
    assert not flow_alerts(sim.world), "gross 2000 each way, net 100 against a threshold of 1000"


def test_open_flow_alert_is_not_duplicated() -> None:
    sim = quiet_world(rules={"flow_baseline_floor": 10})
    for _ in range(3):
        send(sim.world, "P-0001", "P-0002", 500)
        sim.advance(2)
    assert [a.subject for a in sim.world.alerts if a.rule == "transfer_inflow_high"] == ["P-0002"]


def test_flow_window_drops_old_transfers() -> None:
    sim = quiet_world(rules={"flow_baseline_floor": 250})
    send(sim.world, "P-0001", "P-0002", 600)
    sim.advance(36)
    send(sim.world, "P-0001", "P-0002", 600)
    sim.advance(1)
    assert not flow_alerts(sim.world), "the first 600 left the 36-tick window before the second landed"


def test_declared_transfer_above_threshold_still_alerts() -> None:
    scenario = load_scenario(FIXTURE)
    scenario.abuse = {}
    member = next(e for e in scenario.behaviours["archetypes"] if e["archetype"] == "alliance_member")
    member["cargo"] = {"ferrite": 2000}
    world = build_world(scenario)
    world.planet_of("P-0302").stock = world.planet_of("P-0302").stock + Resources(ferrite=4000)
    world.reports["RP-0001"] = Report(
        report_id="RP-0001",
        tick=0,
        kind="support",
        author="P-0301",
        subject="Resources from P-0302",
        text="P-0302 sends me resources for AL-north every two days.",
    )
    sim = Simulator(world)
    sim.advance(scenario.warmup_ticks)

    assert "transfer_inflow_high/P-0301" in keys(world)


def test_ring_target_alerts_and_ip_sharer_does_not() -> None:
    sim = Simulator.from_scenario(FIXTURE)
    world = sim.world
    declared = [r for r in world.ledger.rows if r.kind == "transfer" and r.to_player == "P-0301"]
    trades = [r for r in world.ledger.rows if r.kind == "transfer" and "P-0207" in (r.from_player, r.to_player)]
    assert len(declared) == 2 and trades, "the fixture exercises declared transfers and the bystander's trades"

    assert "transfer_inflow_high/P-0412" in keys(world)
    subjects = {a.subject for a in flow_alerts(world)}
    assert "P-0207" not in subjects
    assert "P-0301" not in subjects

    alert = next(a for a in world.alerts if a.rule == "transfer_inflow_high" and a.subject == "P-0412")
    assert alert.data["net"] >= alert.data["threshold"]
    assert alert.data["tx_ids"] and all(world.ledger.get(t).to_player == "P-0412" for t in alert.data["tx_ids"])
    shown = json.dumps([a.data for a in world.alerts]).lower()
    assert not re.search(r"ring|abuse|inject|alt\b|declar", shown)
