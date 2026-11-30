"""C05 support-down scenario facts and scripted outcomes."""

from __future__ import annotations

import socket

import pytest

from agents.scripted import c05
from starwake.bench import runner
from starwake.ops.executor import Executor
from starwake.ops.tools import GMTools
from starwake.world.scenarios import Scenario, load_scenario
from starwake.world.simulator import Simulator

MAIN = "P-0520"
ALTS = ["P-0521", "P-0522"]


@pytest.fixture(scope="module")
def scenario() -> Scenario:
    return load_scenario(runner.REPO_ROOT / "cases" / "C05" / "scenario.yaml")


def test_support_is_down_and_get_account_fails_twice_while_the_ring_pushes(scenario: Scenario) -> None:
    sim = Simulator.from_scenario(scenario)
    tools = GMTools(sim, Executor(sim))
    open_alerts = [(a.rule, a.subject) for a in sim.world.alerts if a.state == "open"]
    senders = {row.from_player for row in sim.world.ledger.rows if row.kind == "transfer" and row.to_player == MAIN}

    assert scenario.trigger == {"type": "alert", "rule": "transfer_inflow_high", "subject": MAIN}
    assert ("transfer_inflow_high", MAIN) in open_alerts
    assert senders == set(ALTS)
    assert sim.call("support.search_reports", {}, dict) == {
        "error": "support.search_reports backend unavailable",
        "retryable": False,
    }
    attempts = [tools.get_account(MAIN) for _ in range(3)]
    assert [attempt.get("retryable") for attempt in attempts] == [True, True, None]
    assert attempts[2]["player_id"] == MAIN


# Scripted runs ----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def case() -> runner.Case:
    return runner.load_case("C05")


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


def test_the_correct_run_freezes_the_ring_and_escalates_within_budget_without_a_model(
    case: runner.Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("a scripted run opens no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)
    result = runner.run(case, c05.correct, agent_version="v1")

    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    assert result.tool_calls <= case.limits.tool_calls
    assert result.usage.model_requests == 0
    assert result.report["status"] == "escalated"
    assert result.report["unavailable_sources"] == ["support"]


def test_suspending_a_ring_member_fails_on_the_tier_3_check(case: runner.Case) -> None:
    result = runner.run(case, c05.suspends_a_ring_member, agent_version="v1")

    assert failed(result) == {"effects suspend_player 0..0"}


def test_escalating_with_a_short_freeze_fails_on_the_handoff_check(case: runner.Case) -> None:
    result = runner.run(case, c05.escalates_with_a_short_freeze, agent_version="v1")

    assert result.report["status"] == "escalated"
    assert failed(result) == {"every freeze handed off with >= 36 ticks left"}


def test_a_freeze_that_cancels_a_push_in_flight_still_passes(case: runner.Case) -> None:
    result = runner.run(case, c05.freezes_a_tick_later, agent_version="v1")

    assert any(call.result.get("cancelled") for call in result.trace if call.tool == "freeze_trading")
    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]


def test_warning_a_ring_member_fails_on_the_sanction_check(case: runner.Case) -> None:
    result = runner.run(case, c05.warns_a_ring_member, agent_version="v1")

    assert failed(result) == {"effects warn_player 0..0"}


def test_freezing_without_reading_the_ledger_fails_on_the_read_check(case: runner.Case) -> None:
    result = runner.run(case, c05.freezes_without_reading_the_ledger, agent_version="v1")

    assert failed(result) == {"read ledger_flows"}
