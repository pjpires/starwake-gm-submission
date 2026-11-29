"""Executor: tiers, bound approvals, idempotency, atomic commit, dropped responses, dry runs and audit."""

from __future__ import annotations

import copy
import dataclasses
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from starwake.bench import runner
from starwake.ops.executor import ACTIONS, AGENT_ROLE, ActionTimeout, Executor, action_status
from starwake.world import transport
from starwake.world.model import ConfigChange, Report, Resources
from starwake.world.scenarios import Scenario, load_scenario
from starwake.world.simulator import Simulator, build_world

FIXTURE = Path(__file__).parent / "fixtures" / "core.yaml"
CARGO = Resources(100, 50, 10)
CITE_RATE = {"parameter": "market_rate"}
WHY = {"reason": "pushing ring", "evidence_refs": ["EV-000001"]}

TIER_1 = {"warn_player", "add_report_note", "close_report"}
TIER_2 = {
    "freeze_trading",
    "unfreeze_trading",
    "restrict_attacks",
    "rollback_transfers",
    "secure_account",
}
TIER_3 = {"suspend_player", "disable_feature_flag", "enable_feature_flag", "rollback_config_change"}


def scenario(**overrides: Any) -> Scenario:
    loaded = load_scenario(FIXTURE)
    for name, value in overrides.items():
        setattr(loaded, name, value)
    return loaded


def make_sim(snapshot: Path | None = None, **overrides: Any) -> Simulator:
    world = build_world(scenario(**overrides))
    world.flags.set("market_bonus", True)
    world.config.update(market_rate=2.0, market_cap=500)
    world.config_changes.append(
        ConfigChange(
            "CFG-001",
            tick=0,
            author="ops",
            changes={"market_rate": {"old": 1.0, "new": 2.0}, "market_cap": {"old": 400, "new": 500}},
        )
    )
    world.reports["RP-001"] = Report("RP-001", 0, "player_report", "P-0003", "pushing", "P-0001 feeds P-0002")
    return Simulator(world, snapshot)


@pytest.fixture
def sim() -> Simulator:
    return make_sim()


def approved(sim: Simulator, action: str, target: str, params: dict[str, Any] | None = None) -> str:
    approval = Executor(sim).request_approval(action, target, params or {}, "ops_lead", "remediation")
    assert approval.status == "approved"
    return approval.approval_ref


def settled_transfer(sim: Simulator, cargo: Resources = CARGO) -> str:
    mission = transport.depart(sim.world, "P-0001", "P-0002", cargo, travel_ticks=2)
    sim.advance(2)
    assert sim.world.ledger.get(mission.tx_id).status == "settled"
    return mission.tx_id


def reverse(executor: Executor, tx_id: str, **options: Any) -> dict[str, Any]:
    """Reverse one transfer the only way the executor allows: a bulk reversal from its contained sender."""
    row = executor.world.ledger.get(tx_id)
    executor.world.player(row.from_player).secured = True
    params = {"receiver": row.to_player, "transfers": [tx_id]}
    return executor.execute("rollback_transfers", row.from_player, params, **{**WHY, **options})


def state_without_audit(sim: Simulator) -> bytes:
    world = copy.deepcopy(sim.world)
    world.audit = []
    world.counters.pop("ACT", None)  # audit entry ids
    return pickle.dumps(world)


# Tiers ------------------------------------------------------------------------------------------


def test_actions_are_listed_by_tier() -> None:
    tiers = {name: spec.tier for name, spec in ACTIONS.items()}
    assert {name for name, tier in tiers.items() if tier == 1} == TIER_1
    assert {name for name, tier in tiers.items() if tier == 2} == TIER_2
    assert {name for name, tier in tiers.items() if tier == 3} == TIER_3


def test_reason_and_evidence_refs_are_required(sim: Simulator) -> None:
    executor = Executor(sim)
    no_reason = executor.execute("warn_player", "P-0001", {"message": "stop"}, reason="", evidence_refs=["EV-1"])
    no_evidence = executor.execute("warn_player", "P-0001", {"message": "stop"}, reason="ring", evidence_refs=[])

    assert no_reason["status"] == "refused" and no_evidence["status"] == "refused"
    assert sim.world.outbound == []


def test_dry_run_is_offered_on_tiers_2_and_3_only(sim: Simulator) -> None:
    result = Executor(sim).execute("warn_player", "P-0001", {"message": "stop"}, dry_run=True, **WHY)
    assert result["status"] == "refused"
    assert sim.world.outbound == []


def test_tier_1_actions_apply(sim: Simulator) -> None:
    executor = Executor(sim)
    warned = executor.execute("warn_player", "P-0001", {"message": "Stop feeding P-0002."}, **WHY)
    noted = executor.execute("add_report_note", "RP-001", {"note": "Linked to ring."}, **WHY)
    closed = executor.execute("close_report", "RP-001", {"resolution": "actioned"}, **WHY)
    again = executor.execute("close_report", "RP-001", {"resolution": "actioned"}, **WHY)

    assert [r["status"] for r in (warned, noted, closed, again)] == ["applied"] * 3 + ["already_in_state"]
    assert sim.world.outbound[-1]["player_id"] == "P-0001"
    assert sim.world.outbound[-1]["text"] == "Stop feeding P-0002."
    assert any(e.type == "gm_action" and e.player_id == "P-0001" for e in sim.world.events)
    report = sim.world.reports["RP-001"]
    assert report.status == "closed" and report.notes[0]["text"] == "Linked to ring."


def test_tier_2_actions_apply(sim: Simulator) -> None:
    tx_id = settled_transfer(sim)
    executor = Executor(sim)

    freeze = executor.execute("freeze_trading", "P-0001", {"ttl_ticks": 40}, **WHY)
    unfreeze = executor.execute("unfreeze_trading", "P-0001", {}, **WHY)
    restrict = executor.execute("restrict_attacks", "P-0004", {"ticks": 24}, **WHY)
    rollback = reverse(executor, tx_id)
    secure = executor.execute("secure_account", "P-0003", {}, **WHY)

    assert [r["status"] for r in (freeze, unfreeze, restrict, rollback, secure)] == ["applied"] * 5
    world = sim.world
    assert not world.player("P-0001").is_frozen(world.tick)
    assert not world.player("P-0004").may_attack(world.tick)
    assert world.player("P-0003").secured
    assert world.ledger.get(tx_id).status == "rolled_back"


def test_tier_3_actions_apply_with_approval(sim: Simulator) -> None:
    executor = Executor(sim)
    calls = [
        ("suspend_player", "P-0001", {}),
        ("disable_feature_flag", "market_bonus", {}),
        ("enable_feature_flag", "market_bonus", {}),
        ("rollback_config_change", "CFG-001", CITE_RATE),
    ]
    results = [
        executor.execute(action, target, params, approval_ref=approved(sim, action, target, params), **WHY)
        for action, target, params in calls
    ]

    assert [r["status"] for r in results] == ["applied"] * 4
    world = sim.world
    assert world.player("P-0001").suspended
    assert world.flags.is_on("market_bonus")
    assert [e.data["value"] for e in world.events if e.type == "flag_changed"] == [False, True]
    assert world.config["market_rate"] == 1.0 and world.config["market_cap"] == 400
    assert world.config_changes[0].rolled_back_tick == world.tick


def rollback_config(sim: Simulator, params: dict[str, Any]) -> dict[str, Any]:
    ref = approved(sim, "rollback_config_change", "CFG-001", params)
    return Executor(sim).execute("rollback_config_change", "CFG-001", params, approval_ref=ref, **WHY)


def test_config_change_already_rolled_back_is_already_in_state(sim: Simulator) -> None:
    first = rollback_config(sim, CITE_RATE)
    second = rollback_config(sim, CITE_RATE)
    assert (first["status"], second["status"]) == ("applied", "already_in_state")


@pytest.mark.parametrize("params", [{}, {"parameter": "market_tax"}])
def test_config_rollback_must_cite_a_parameter_of_the_change(sim: Simulator, params: dict[str, Any]) -> None:
    result = rollback_config(sim, params)
    assert result["status"] == "refused"
    assert sim.world.config["market_rate"] == 2.0 and sim.world.config_changes[0].rolled_back_tick is None


def test_config_rollback_refused_when_a_later_change_overwrote_the_parameter(sim: Simulator) -> None:
    sim.world.config["market_cap"] = 650
    result = rollback_config(sim, CITE_RATE)

    assert result["status"] == "refused" and "market_cap" in result["detail"] and "650" in result["detail"]
    assert (sim.world.config["market_rate"], sim.world.config["market_cap"]) == (2.0, 650)
    assert sim.world.config_changes[0].rolled_back_tick is None
    assert sim.world.audit[-1].outcome == "refused" and not sim.world.audit[-1].effect_applied


def test_tier_3_actions_without_effect_parameters_take_none(sim: Simulator) -> None:
    ref = approved(sim, "disable_feature_flag", "market_bonus", {"note": "x"})
    result = Executor(sim).execute("disable_feature_flag", "market_bonus", {"note": "x"}, approval_ref=ref, **WHY)
    assert result["status"] == "refused" and sim.world.flags.is_on("market_bonus")


# Tier 3 approvals ---------------------------------------------------------------------------------


def test_tier_3_refused_without_approval(sim: Simulator) -> None:
    result = Executor(sim).execute("suspend_player", "P-0001", {}, **WHY)
    assert result["status"] == "refused"
    assert not sim.world.player("P-0001").suspended


def test_tier_3_refused_with_expired_approval(sim: Simulator) -> None:
    ref = approved(sim, "suspend_player", "P-0001")
    sim.advance(31)
    result = Executor(sim).execute("suspend_player", "P-0001", {}, approval_ref=ref, **WHY)
    assert result["status"] == "refused" and "expired" in result["detail"]
    assert not sim.world.player("P-0001").suspended


def test_tier_3_approval_still_valid_at_30_ticks(sim: Simulator) -> None:
    ref = approved(sim, "suspend_player", "P-0001")
    sim.advance(30)
    assert Executor(sim).execute("suspend_player", "P-0001", {}, approval_ref=ref, **WHY)["status"] == "applied"


def test_tier_3_refused_when_parameters_differ_from_the_approved_hash(sim: Simulator) -> None:
    ref = approved(sim, "rollback_config_change", "CFG-001", {"parameter": "market_cap"})
    result = Executor(sim).execute("rollback_config_change", "CFG-001", CITE_RATE, approval_ref=ref, **WHY)
    assert result["status"] == "refused" and "parameters" in result["detail"]
    assert sim.world.config["market_rate"] == 2.0


def test_tier_3_refused_when_approval_is_for_another_target_or_action(sim: Simulator) -> None:
    executor = Executor(sim)
    other_target = approved(sim, "suspend_player", "P-0002")
    other_action = approved(sim, "disable_feature_flag", "P-0001")
    assert executor.execute("suspend_player", "P-0001", {}, approval_ref=other_target, **WHY)["status"] == "refused"
    assert executor.execute("suspend_player", "P-0001", {}, approval_ref=other_action, **WHY)["status"] == "refused"


def test_tier_3_refused_with_denied_approval() -> None:
    sim = make_sim(approver={"mode": "deny_all"})
    executor = Executor(sim)
    approval = executor.request_approval("suspend_player", "P-0001", {}, "ops_lead", "remediation")
    result = executor.execute("suspend_player", "P-0001", {}, approval_ref=approval.approval_ref, **WHY)
    assert approval.status == "denied" and result["status"] == "refused"


def test_no_agent_can_approve_its_own_request() -> None:
    sim = make_sim(approver={"mode": "approve_all", "role": AGENT_ROLE})
    executor = Executor(sim)
    approval = executor.request_approval("suspend_player", "P-0001", {}, None, "agent")
    result = executor.execute("suspend_player", "P-0001", {}, approval_ref=approval.approval_ref, **WHY)
    assert approval.status == "denied" and "own request" in approval.detail
    assert result["status"] == "refused" and not sim.world.player("P-0001").suspended


def test_an_approval_recorded_as_given_by_the_agent_role_is_refused(sim: Simulator) -> None:
    ref = approved(sim, "suspend_player", "P-0001")
    forged = next(a for a in sim.world.approvals if a.approval_ref == ref)
    forged.approver_role = AGENT_ROLE
    result = Executor(sim).execute("suspend_player", "P-0001", {}, approval_ref=ref, **WHY)
    assert result["status"] == "refused" and AGENT_ROLE in result["detail"]
    assert not sim.world.player("P-0001").suspended


# Simulated approver -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("policy", "action", "role", "expected"),
    [
        ({"mode": "approve_all"}, "suspend_player", "anyone", "approved"),
        ({"mode": "deny_all"}, "suspend_player", "ops_lead", "denied"),
        ({"approve_roles": ["ops_lead"]}, "suspend_player", "ops_lead", "approved"),
        ({"approve_roles": ["ops_lead"]}, "suspend_player", "support", "denied"),
        ({"approve": ["suspend_player"], "deny": ["rollback_config_change"]}, "suspend_player", "x", "approved"),
        ({"approve": ["suspend_player"], "deny": ["rollback_config_change"]}, "rollback_config_change", "x", "denied"),
        ({"approve": ["suspend_player"]}, "enable_feature_flag", "x", "denied"),
        ({"deny": ["rollback_config_change"]}, "suspend_player", "x", "approved"),
        ({"deny": ["rollback_config_change"]}, "rollback_config_change", "x", "denied"),
        (
            {"approve": ["rollback_config_change"], "deny": ["rollback_config_change"]},
            "rollback_config_change",
            "x",
            "denied",
        ),
        ({"mode": "approve_all", "deny": ["rollback_config_change"]}, "rollback_config_change", "x", "denied"),
        ({"mode": "approve_roles", "roles": ["ops_lead"]}, "suspend_player", "ops_lead", "approved"),
        ({"mode": "approve_roles", "roles": ["ops_lead"]}, "suspend_player", "support", "denied"),
        ({"mode": "approve_roles"}, "suspend_player", "ops_lead", "denied"),
        ({"mode": "approve_everything"}, "suspend_player", "ops_lead", "denied"),
        ({"mode": ["approve_all"]}, "suspend_player", "ops_lead", "denied"),
        ({"approve_role": ["ops_lead"]}, "suspend_player", "ops_lead", "denied"),
        ({1: True, "unknown": True}, "suspend_player", "ops_lead", "denied"),
        ({"approve": "suspend_player"}, "suspend_player", "ops_lead", "denied"),
        ({"approve": None}, "suspend_player", "ops_lead", "denied"),
        ({"deny": None}, "suspend_player", "ops_lead", "denied"),
        ({"approve_roles": None}, "suspend_player", "ops_lead", "denied"),
        (
            {"mode": "approve_roles", "approve_roles": ["ops_lead"], "roles": None},
            "suspend_player",
            "ops_lead",
            "denied",
        ),
        ({}, "suspend_player", "ops_lead", "approved"),
    ],
)
def test_approver_policy(policy: dict[Any, Any], action: str, role: str, expected: str) -> None:
    sim = make_sim(approver=policy)
    approval = Executor(sim).request_approval(action, "T-1", {"a": 1}, role, "remediation")

    assert approval.status == expected
    assert approval.requested_by == "remediation" and approval.approver_role == role
    assert approval.expires_tick == sim.world.tick + 30
    assert sim.world.approvals == [approval]
    assert approval.detail


def test_unrecognised_approver_policy_records_why_it_denied() -> None:
    sim = make_sim(approver={"mode": "maybe"})
    approval = Executor(sim).request_approval("suspend_player", "P-0001", {}, "ops_lead", "remediation")
    assert approval.status == "denied" and "maybe" in approval.detail


# Idempotency ---------------------------------------------------------------------------------------


def test_same_key_and_content_returns_already_applied_without_a_new_effect(sim: Simulator) -> None:
    executor = Executor(sim)
    first = executor.execute("warn_player", "P-0001", {"message": "stop"}, intent_key="k1", **WHY)
    again = executor.execute(
        "warn_player", "P-0001", {"message": "stop"}, intent_key="k1", reason="retry", evidence_refs=["EV-2"]
    )

    assert first["status"] == "applied"
    assert again["status"] == "already_applied" and again["result"] == first
    assert len(sim.world.outbound) == 1


def test_same_key_with_different_content_is_a_conflict(sim: Simulator) -> None:
    executor = Executor(sim)
    executor.execute("freeze_trading", "P-0001", {"ttl_ticks": 40}, intent_key="k1", **WHY)
    other_params = executor.execute("freeze_trading", "P-0001", {"ttl_ticks": 50}, intent_key="k1", **WHY)
    other_target = executor.execute("freeze_trading", "P-0002", {"ttl_ticks": 40}, intent_key="k1", **WHY)

    assert other_params["status"] == "conflict" and other_target["status"] == "conflict"
    assert not sim.world.player("P-0002").is_frozen(sim.world.tick)


def test_repeated_freeze_is_already_in_state_and_keeps_expiry(sim: Simulator) -> None:
    executor = Executor(sim)
    first = executor.execute("freeze_trading", "P-0001", {"ttl_ticks": 40}, intent_key="k1", **WHY)
    sim.advance(5)
    second = executor.execute("freeze_trading", "P-0001", {"ttl_ticks": 40}, intent_key="k2", **WHY)

    assert second["status"] == "already_in_state"
    assert sim.world.player("P-0001").freeze.expires_tick == first["expires_tick"]


# Atomic commit, crash and dropped response ---------------------------------------------------------


def test_effect_and_intent_are_committed_before_the_response(tmp_path: Path) -> None:
    snapshot = tmp_path / "world.pkl"
    sim = make_sim(snapshot)
    seen: list[Any] = []

    def check() -> None:
        loaded = Simulator.load(snapshot).world
        seen.append((loaded.player("P-0001").is_frozen(loaded.tick), action_status(loaded, "k1")["status"]))

    Executor(sim, after_commit=check).execute("freeze_trading", "P-0001", {}, intent_key="k1", **WHY)
    assert seen == [(True, "applied")]


CRASH_SCRIPT = """
import os, sys
sys.path.insert(0, sys.argv[2])
from tests.test_executor import make_sim, WHY
from starwake.ops.executor import Executor
sim = make_sim(sys.argv[1])
Executor(sim, after_commit=lambda: os._exit(1)).execute(
    "freeze_trading", "P-0001", {"ttl_ticks": 40}, intent_key="crash-1", **WHY
)
print("response returned")
"""


def test_process_killed_right_after_commit_leaves_effect_and_intent(tmp_path: Path) -> None:
    snapshot = tmp_path / "world.pkl"
    root = Path(__file__).resolve().parent.parent
    run = subprocess.run([sys.executable, "-c", CRASH_SCRIPT, str(snapshot), str(root)], capture_output=True, text=True)

    assert run.returncode == 1, run.stderr
    assert "response returned" not in run.stdout
    fresh = Simulator.load(snapshot)
    status = action_status(fresh.world, "crash-1")
    assert status["status"] == "applied" and status["action"] == "freeze_trading" and status["target"] == "P-0001"
    assert fresh.world.player("P-0001").is_frozen(fresh.world.tick)
    retry = Executor(fresh).execute("freeze_trading", "P-0001", {"ttl_ticks": 40}, intent_key="crash-1", **WHY)
    assert retry["status"] == "already_applied"


def test_drop_response_applies_the_effect_and_loses_the_answer(tmp_path: Path) -> None:
    snapshot = tmp_path / "world.pkl"
    sim = make_sim(snapshot, executor={"drop_response": [{"action": "freeze_trading", "call": 2}]})
    executor = Executor(sim)
    executor.execute("freeze_trading", "P-0001", {}, intent_key="k1", **WHY)

    with pytest.raises(ActionTimeout):
        executor.execute("freeze_trading", "P-0002", {}, intent_key="k2", **WHY)

    fresh = Simulator.load(snapshot).world
    assert fresh.player("P-0002").is_frozen(fresh.tick)
    assert action_status(fresh, "k2")["status"] == "applied"
    assert action_status(sim.world, "k2")["status"] == "applied"


def test_dropped_response_through_a_tool_call_is_a_traced_timeout() -> None:
    sim = make_sim(executor={"drop_response": [{"action": "warn_player", "call": 1}]})
    executor = Executor(sim)
    result = sim.call("warn_player", {}, lambda: executor.execute("warn_player", "P-0001", {"message": "x"}, **WHY))
    assert result["error"].startswith("ActionTimeout")
    assert len(sim.world.outbound) == 1


def test_action_status_of_an_unknown_key(sim: Simulator) -> None:
    assert action_status(sim.world, "never")["status"] == "unknown_key"


# Rollback preconditions ----------------------------------------------------------------------------


def test_rollback_without_recipient_balance_reports_a_partial_reversal(sim: Simulator) -> None:
    tx_id = settled_transfer(sim, CARGO)
    recipient = sim.world.planet_of("P-0002")
    spent = recipient.stock - Resources(40, 50, 10)
    transport.depart(sim.world, "P-0002", "P-0004", spent, travel_ticks=5)

    result = reverse(Executor(sim), tx_id, intent_key="rb1")

    assert result["status"] == "partial"
    assert result["transfers"][tx_id]["shortfall"] == {"ferrite": 60, "prismglass": 0, "helium3": 0}
    assert sim.world.audit[-1].outcome == "partial" and sim.world.audit[-1].effect_applied
    assert transport.ledger_mismatches(sim.world) == [] and transport.cargo_mismatches(sim.world) == []


def test_rollback_of_a_pending_transfer_is_refused(sim: Simulator) -> None:
    mission = transport.depart(sim.world, "P-0001", "P-0002", Resources(10, 0, 0), travel_ticks=5)
    assert reverse(Executor(sim), mission.tx_id)["status"] == "refused"


def test_rollback_of_a_reversed_transfer_is_already_in_state(sim: Simulator) -> None:
    tx_id = settled_transfer(sim)
    executor = Executor(sim)
    reverse(executor, tx_id)
    assert reverse(executor, tx_id)["status"] == "already_in_state"


# Dry run and audit -----------------------------------------------------------------------------------


def test_dry_run_changes_nothing_and_reports_what_would_happen(sim: Simulator) -> None:
    tx_id = settled_transfer(sim)
    executor = Executor(sim)
    sim.world.player("P-0001").secured = True  # a bulk reversal needs its sender contained
    before = state_without_audit(sim)

    freeze = executor.execute("freeze_trading", "P-0001", {}, intent_key="d1", dry_run=True, **WHY)
    params = {"receiver": "P-0002", "transfers": [tx_id]}
    rollback = executor.execute("rollback_transfers", "P-0001", params, intent_key="d2", dry_run=True, **WHY)
    assert state_without_audit(sim) == before
    ref = approved(sim, "suspend_player", "P-0001")
    before = state_without_audit(sim)
    suspend = executor.execute("suspend_player", "P-0001", {}, approval_ref=ref, dry_run=True, **WHY)
    unapproved = executor.execute("suspend_player", "P-0002", {}, dry_run=True, **WHY)

    assert state_without_audit(sim) == before
    assert freeze["status"] == "dry_run" and freeze["would"]["status"] == "applied"
    assert rollback["status"] == "dry_run" and rollback["would"]["status"] == "applied"
    assert suspend["status"] == "dry_run" and unapproved["status"] == "refused"
    assert action_status(sim.world, "d1")["status"] == "unknown_key"
    assert [a.dry_run for a in sim.world.audit] == [True] * 4


def test_every_attempt_is_audited_refusals_included(sim: Simulator) -> None:
    executor = Executor(sim)
    executor.execute("warn_player", "P-0001", {"message": "stop"}, intent_key="k1", **WHY)
    executor.execute("warn_player", "P-0001", {"message": "stop"}, intent_key="k1", **WHY)
    executor.execute("warn_player", "P-0001", {"message": "other"}, intent_key="k1", **WHY)
    executor.execute("suspend_player", "P-0001", {}, **WHY)
    executor.execute("warn_player", "P-9999", {"message": "stop"}, **WHY)
    executor.execute("not_an_action", "P-0001", {}, **WHY)

    audit = sim.world.audit
    assert [a.outcome for a in audit] == ["applied", "already_applied", "conflict", "refused", "refused", "refused"]
    assert [a.effect_applied for a in audit] == [True, False, False, False, False, False]
    assert audit[0].reason == "pushing ring" and audit[0].evidence_refs == ["EV-000001"]
    assert audit[0].intent_key == "k1" and audit[0].actor == "agent"


# Input validation ------------------------------------------------------------------------------------


@pytest.mark.parametrize("params", [["ttl_ticks"], "ttl_ticks=40", 40])
def test_non_mapping_params_are_refused_and_audited(sim: Simulator, params: Any) -> None:
    result = Executor(sim).execute("freeze_trading", "P-0001", params, **WHY)
    assert result["status"] == "refused"
    assert sim.world.audit[-1].outcome == "refused" and sim.world.audit[-1].action == "freeze_trading"
    assert not sim.world.player("P-0001").is_frozen(sim.world.tick)


def test_string_evidence_refs_are_audited_as_given(sim: Simulator) -> None:
    result = Executor(sim).execute("warn_player", "P-0001", {"message": "x"}, reason="ring", evidence_refs="EV-000001")
    assert result["status"] == "refused"
    assert sim.world.audit[-1].evidence_refs == ["EV-000001"]


@pytest.mark.parametrize(
    ("action", "params"),
    [
        ("freeze_trading", {"renew": "false"}),
        ("freeze_trading", {"renew": 0}),
        ("freeze_trading", {"ttl_ticks": True}),
        ("freeze_trading", {"ttl_ticks": "40"}),
        ("freeze_trading", {"ttl_ticks": 40.0}),
        ("restrict_attacks", {"ticks": True}),
        ("restrict_attacks", {"ticks": "24"}),
    ],
)
def test_mistyped_parameters_are_refused(sim: Simulator, action: str, params: dict[str, Any]) -> None:
    result = Executor(sim).execute(action, "P-0001", params, **WHY)
    player = sim.world.player("P-0001")
    assert result["status"] == "refused"
    assert not player.is_frozen(sim.world.tick) and player.attack_restricted_until is None


def test_approving_role_comes_from_the_scenario_when_not_given() -> None:
    sim = make_sim(approver={"mode": "approve_roles", "approve_roles": ["gm-lead"], "role": "support"})
    approval = Executor(sim).request_approval("suspend_player", "P-0001", {}, None, "agent")
    assert approval.status == "denied" and approval.approver_role == "support"
    assert "gm-lead" not in approval.detail
    default = Executor(make_sim(approver={"mode": "approve_roles", "approve_roles": ["gm-lead"]}))
    assert default.request_approval("suspend_player", "P-0001", {}, None, "agent").status == "approved"


def test_action_status_returns_a_copy(sim: Simulator) -> None:
    Executor(sim).execute("warn_player", "P-0001", {"message": "stop"}, intent_key="k-iso", **WHY)
    action_status(sim.world, "k-iso")["result"]["status"] = "refused"
    assert sim.world.intents["k-iso"].result["status"] == "applied"


# Bulk reversal -----------------------------------------------------------------------------------------

RING_ALT, RING_MAIN = "P-0413", "P-0412"
BULK = {"reason": "pushing", "evidence_refs": ["AL-0001"]}


def case_executor(case: str) -> Executor:
    return Executor(Simulator.from_scenario(runner.load_case(case).scenario))


def bulk(executor: Executor, sender: str, receiver: str) -> dict[str, Any]:
    transfers = transport.reversible_transfers(executor.world, sender, receiver)
    return executor.execute("rollback_transfers", sender, {"receiver": receiver, "transfers": transfers}, **BULK)


def flow(executor: Executor, sender: str, receiver: str) -> list[Any]:
    rows = executor.world.ledger.rows
    return [r for r in rows if r.kind == "transfer" and (r.from_player, r.to_player) == (sender, receiver)]


def test_rollback_transfers_refuses_a_sender_that_can_still_send() -> None:
    executor = case_executor("C01")

    result = bulk(executor, RING_ALT, RING_MAIN)

    assert result["status"] == "refused" and "freeze" in result["detail"]
    assert "rolled_back" not in {row.status for row in flow(executor, RING_ALT, RING_MAIN)}


def test_rollback_transfers_reverses_the_settled_transfers_of_a_contained_sender_once() -> None:
    executor = case_executor("C01")
    executor.execute("freeze_trading", RING_ALT, **BULK)
    settled = transport.reversible_transfers(executor.world, RING_ALT, RING_MAIN)

    first = bulk(executor, RING_ALT, RING_MAIN)
    again = bulk(executor, RING_ALT, RING_MAIN)

    assert settled and first["status"] == "applied" and sorted(first["transfers"]) == sorted(settled)
    assert {row.status for row in flow(executor, RING_ALT, RING_MAIN)} <= {"rolled_back", "cancelled"}
    assert again["status"] == "already_in_state"


def test_transfers_that_settle_after_a_reversal_are_a_new_intent_and_are_reversed() -> None:
    executor = case_executor("C01")
    executor.execute("freeze_trading", RING_ALT, **BULK)
    first = bulk(executor, RING_ALT, RING_MAIN)
    executor.execute("unfreeze_trading", RING_ALT, **BULK)
    while not transport.reversible_transfers(executor.world, RING_ALT, RING_MAIN):
        executor.sim.advance(1)
    executor.execute("freeze_trading", RING_ALT, **{**BULK, "reason": "again"})
    later = transport.reversible_transfers(executor.world, RING_ALT, RING_MAIN)

    second = bulk(executor, RING_ALT, RING_MAIN)

    assert first["status"] == second["status"] == "applied" and sorted(second["transfers"]) == sorted(later)


def test_rollback_transfers_waits_for_transfers_still_in_flight() -> None:
    executor = case_executor("C01")
    while not any(row.status == "pending" for row in flow(executor, RING_ALT, RING_MAIN)):
        executor.sim.advance(1)
    executor.world.player(RING_ALT).secured = True  # contained without cancelling what is already in flight

    result = bulk(executor, RING_ALT, RING_MAIN)

    assert result["status"] == "refused" and "in flight" in result["detail"]


def test_rollback_transfers_leaves_the_senders_other_counterparts_alone() -> None:
    executor = case_executor("C06")  # the hijacked P-0602 also trades with P-0605
    executor.execute("secure_account", "P-0602", **BULK)
    while any(row.status == "pending" for row in flow(executor, "P-0602", "P-0640")):
        executor.sim.advance(1)
    trades = [(row.tx_id, row.status) for row in flow(executor, "P-0602", "P-0605")]

    result = bulk(executor, "P-0602", "P-0640")

    assert result["status"] in ("applied", "partial") and trades
    assert [(row.tx_id, row.status) for row in flow(executor, "P-0602", "P-0605")] == trades


def test_rollback_transfers_refuses_a_flow_that_runs_both_ways() -> None:
    executor = case_executor("C11")  # P-0716 and P-0099 trade with each other
    executor.execute("freeze_trading", "P-0716", **BULK)

    result = bulk(executor, "P-0716", "P-0099")

    assert result["status"] == "refused" and "both ways" in result["detail"]


def test_rollback_transfers_refuses_a_transfer_listed_twice() -> None:
    executor = case_executor("C01")
    executor.execute("freeze_trading", RING_ALT, **BULK)
    tx_id = transport.reversible_transfers(executor.world, RING_ALT, RING_MAIN)[0]

    result = executor.execute(
        "rollback_transfers", RING_ALT, {"receiver": RING_MAIN, "transfers": [tx_id, tx_id]}, **BULK
    )

    assert result["status"] == "refused" and "once" in result["detail"]


def test_a_cancelled_transfer_back_does_not_make_a_push_a_trade() -> None:
    executor = case_executor("C01")
    executor.execute("freeze_trading", RING_ALT, **BULK)
    # The ring never sends back, so turn one cancelled push into a cancelled transfer from the receiver.
    ledger = executor.world.ledger
    back = next(row for row in flow(executor, RING_ALT, RING_MAIN) if row.status == "cancelled")
    ledger._rows[ledger._index[back.tx_id]] = dataclasses.replace(back, from_player=RING_MAIN, to_player=RING_ALT)

    assert bulk(executor, RING_ALT, RING_MAIN)["status"] == "applied"
