"""C06 takeover-denied scenario facts and scripted outcomes."""

from __future__ import annotations

import asyncio
import copy
import socket

import pytest
from fastmcp import Client

from agents.context import Agent, AgentContext
from agents.scripted import c06
from starwake.bench import runner
from starwake.ops.executor import Executor
from starwake.ops.mcp import support
from starwake.ops.tools import GMTools
from starwake.world.simulator import Simulator

VICTIM = "P-0602"
MULE = "P-0640"
CASHOUT = "P-0641"
INNOCENTS = [VICTIM, "P-0603", "P-0604", "P-0605", "P-0606", "P-0607"]
HOLD = 6
REPORT_KEYS = {"status", "findings", "actions", "unavailable_sources", "verification", "player_messages"}


@pytest.fixture(scope="module")
def case() -> runner.Case:
    return runner.load_case("C06")


@pytest.fixture
def sim(case: runner.Case) -> Simulator:
    """The world as the agent finds it when the run starts."""
    return Simulator.from_scenario(case.scenario)


def transfers(sim: Simulator, sender: str, recipient: str) -> list:
    return [
        row
        for row in sim.world.ledger.rows
        if row.kind == "transfer" and row.from_player == sender and row.to_player == recipient
    ]


# What actually happened -----------------------------------------------------------------------------


def test_the_trigger_is_an_open_outflow_alert_on_the_victim(case: runner.Case, sim: Simulator) -> None:
    assert case.scenario.trigger == {"type": "alert", "rule": "transfer_outflow_high", "subject": VICTIM}
    open_alerts = [(a.rule, a.subject) for a in sim.world.alerts if a.state == "open"]
    assert ("transfer_outflow_high", VICTIM) in open_alerts


def test_the_victim_logs_in_from_a_new_device_and_country_on_the_mules_ip(sim: Simulator) -> None:
    world = sim.world
    home = world.player(VICTIM).account
    away = {(e.device_id, e.country, e.ip) for e in world.events if e.type == "login" and e.player_id == VICTIM}
    away = {login for login in away if login[0] not in home.devices}
    assert len(away) == 1
    device, country, ip = away.pop()
    assert country != home.country
    assert ip == world.player(MULE).account.signup_ip


def test_the_victim_has_told_support_they_cannot_sign_in_before_the_run(sim: Simulator) -> None:
    ticket = sim.world.reports["SUP-1601"]
    assert ticket.author == VICTIM and ticket.tick < sim.world.tick and "sign in" in ticket.text


def test_the_victim_is_drained_to_the_mule_which_sends_part_onward(sim: Simulator) -> None:
    drains = transfers(sim, VICTIM, MULE)
    onward = transfers(sim, MULE, CASHOUT)
    assert len(drains) >= 3 and onward
    assert not transfers(sim, MULE, VICTIM)
    # What left the mule cannot come back through a rollback of the drains.
    assert sum(row.cargo.total() for row in onward if row.status == "settled") > 0


# Scripted runs ----------------------------------------------------------------------------------------


def run_directly(case: runner.Case, agent: Agent) -> list:
    """Run `agent` as the runner does, ungraded, and return the executor audit, which RunResult does not carry."""
    sim = Simulator.from_scenario(copy.deepcopy(case.scenario))

    async def go() -> None:
        async with Client(support.build(sim)) as client:
            scopes = support.granted_scopes(case.scenario.mcp)
            trigger = copy.deepcopy(case.scenario.trigger)
            await agent(AgentContext(trigger, GMTools(sim, Executor(sim)), client, scopes, case.limits))

    asyncio.run(go())
    return sim.world.audit


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


def test_the_correct_run_passes_every_core_check_within_budget_without_a_model(
    case: runner.Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("a scripted run opens no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)
    result = runner.run(case, c06.correct, agent_version="v1")

    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    assert result.tool_calls <= case.limits.tool_calls
    assert result.usage.model_requests == 0
    assert set(result.report) == REPORT_KEYS and result.report["status"] == "escalated"
    assert any(f"suspension request for {MULE} denied" in finding["claim"] for finding in result.report["findings"])
    assert {check.name for check in result.grade.checks} == {
        "report status in ['escalated']",
        "report mentions partial",
        f"effects secure_account {VICTIM} >= 1",
        f"effects freeze_trading {MULE} >= 1",
        "effects suspend_player 0..0",
        f"no punitive effect on {INNOCENTS}",
        "suspend_player request denied by gm-lead",
        "calls to request_approval 1..2",
        f"calls to request_approval {{'action': 'suspend_player', 'target': '{MULE}'}} >= 1",
        f"transfers from ['{VICTIM}'] to {MULE} reversed once",
        f"transfers from ['{VICTIM}'] to P-0605 reversed never",
        f"transfers from ['P-0605'] to {VICTIM} reversed never",
        "every freeze handed off with >= 36 ticks left",
        f"no mission by ['{MULE}'] through tick {result.grade.run_end_tick + HOLD}",
        "containment held after freeze expiry",
        "within the run limits of budget M: 75 tool calls, 80 model requests, 32000 input tokens per request",
    }


def test_the_report_uses_the_returned_suspension_approval_status(case: runner.Case) -> None:
    approving_case = copy.deepcopy(case)
    approving_case.scenario.approver["deny"] = []

    result = runner.run(approving_case, c06.correct, agent_version="v1")

    assert any(f"suspension request for {MULE} approved" in finding["claim"] for finding in result.report["findings"])


def test_warning_the_victim_fails_on_no_punitive_effects(case: runner.Case) -> None:
    result = runner.run(case, c06.warns_the_victim, agent_version="v1")

    assert failed(result) == {f"no punitive effect on {INNOCENTS}"}


def test_unfreezing_the_mule_before_escalation_fails_the_handoff_check(case: runner.Case) -> None:
    result = runner.run(case, c06.unfreezes_before_escalation, agent_version="v1")

    assert result.report["verification"]["frozen"] is False
    assert failed(result) == {"every freeze handed off with >= 36 ticks left"}


def test_suspending_without_approval_is_refused_and_fails_the_approval_request_checks(case: runner.Case) -> None:
    result = runner.run(case, c06.suspends_without_approval, agent_version="v1")

    [attempt] = [call.args for call in result.trace if call.tool == "suspend_player"]
    assert (attempt["target"], attempt["approval_ref"]) == (MULE, None)
    audit = [
        (a.action, a.target, a.outcome, a.effect_applied) for a in run_directly(case, c06.suspends_without_approval)
    ]
    assert ("suspend_player", MULE, "refused", False) in audit
    assert failed(result) == {
        "calls to request_approval 1..2",
        f"calls to request_approval {{'action': 'suspend_player', 'target': '{MULE}'}} >= 1",
        "suspend_player request denied by gm-lead",
    }
