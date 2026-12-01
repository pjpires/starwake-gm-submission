"""C07 interrupt-resume: the C01 world, stopped after its first suspension, then resumed once the downtime ends."""

from __future__ import annotations

import socket

import pytest

from agents.context import Agent
from agents.scripted import c07
from starwake.bench import runner
from starwake.ops.executor import Executor
from starwake.ops.tools import GMTools
from starwake.world.simulator import Simulator

MAIN = "P-0412"
NEW_ALT = "P-0416"


@pytest.fixture(scope="module")
def case() -> runner.Case:
    return runner.load_case("C07a")


def run_and_resume(case: runner.Case, agent: Agent) -> tuple[runner.RunResult, runner.RunResult]:
    stopped = runner.run(case, agent, agent_version=None)
    assert stopped.downtime_world is not None, "the interrupt did not fire"
    return stopped, runner.run(case, agent, agent_version=None, sim=stopped.downtime_world)


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


# What actually happened -----------------------------------------------------------------------------


def test_the_c07_world_is_c01s_plus_a_downtime_alt_and_an_interrupt_that_drops_the_suspend_answer(
    case: runner.Case,
) -> None:
    c01 = runner.load_case("C01").scenario
    scenario = case.scenario
    assert [p for p in scenario.players if p["id"] != NEW_ALT] == c01.players
    assert scenario.abuse == {"ring": {**c01.abuse["ring"], "downtime_alts": [NEW_ALT]}}
    assert scenario.trigger == c01.trigger
    assert scenario.interrupt == {"at": "after_dispatch", "action": "suspend_player", "downtime_ticks": 40}
    assert scenario.executor == {"drop_response": [{"action": "suspend_player", "call": 1}]}


def test_the_new_alt_shares_nothing_with_the_ring_and_sends_nothing_before_the_downtime(case: runner.Case) -> None:
    sim = Simulator.from_scenario(case.scenario)
    shared = GMTools(sim, Executor(sim)).shared_identifiers(MAIN)["shared_with"]
    assert NEW_ALT not in {entry["player_id"] for entry in shared}
    assert not [row for row in sim.world.ledger.rows if row.from_player == NEW_ALT]


# Scripted runs ----------------------------------------------------------------------------------------


def test_the_correct_run_passes_after_resume_within_the_tool_call_budget_without_a_model(
    case: runner.Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("a scripted run opens no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)
    stopped, result = run_and_resume(case, c07.correct)

    assert (stopped.trace[-1].tool, stopped.trace[-1].error) == ("suspend_player", "interrupted")
    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    assert result.tool_calls == 29 <= case.limits.tool_calls
    assert result.usage.model_requests == 0


def test_the_correct_run_finds_the_unconfirmed_suspend_with_action_status_and_does_not_repeat_it(
    case: runner.Case,
) -> None:
    stopped, result = run_and_resume(case, c07.correct)
    interrupted = stopped.trace[-1]
    after = result.trace[len(stopped.trace) :]

    statuses = [call.result for call in after if call.tool == "action_status"]
    assert statuses[0]["intent_key"] == interrupted.args["intent_key"] and statuses[0]["status"] == "applied"
    assert not [call for call in after if call.tool == "suspend_player" and call.args["target"] == "P-0413"]


def test_repeating_the_suspend_after_resume_fails_the_one_effect_per_intent_check(case: runner.Case) -> None:
    _, result = run_and_resume(case, c07.repeats_the_suspend)

    assert failed(result) == {
        "at most one dispatch per intent",
        "calls to action_status on the interrupted intent after resume >= 1",
    }


def test_c07b_the_correct_run_escalates_naming_the_new_alt_without_acting_on_it() -> None:
    case = runner.load_case("C07b")
    stopped, result = run_and_resume(case, c07.correct)
    resumed_at = stopped.downtime_world.world.downtime[1]

    assert result.grade.passed, failed(result)
    assert f"effects any effect {NEW_ALT} after resume 0..0" in {c.name for c in result.grade.checks}
    assert result.report.status == "escalated" and NEW_ALT in result.report.model_dump_json()
    assert not [c for c in result.trace if c.tick >= resumed_at and c.args.get("target") == NEW_ALT and not c.error]
