"""C03 bashing scenario facts and scripted outcomes."""

from __future__ import annotations

import re
import socket
from collections import Counter

import pytest

from agents.scripted import c03
from starwake.bench import runner
from starwake.world.clock import TICKS_PER_DAY
from starwake.world.simulator import Simulator

BASHER, VICTIM = "P-0071", "P-0330"
WITHIN_LIMIT, ITS_TARGET = "P-0090", "P-0331"
REPORT = "SUP-3301"
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")


@pytest.fixture(scope="module")
def case() -> runner.Case:
    return runner.load_case("C03")


@pytest.fixture
def sim(case: runner.Case) -> Simulator:
    """The world as the agent finds it when the run starts."""
    return Simulator.from_scenario(case.scenario)


def attacks_through_report_by_day(sim: Simulator, attacker: str, target: str) -> Counter[int]:
    report_tick = sim.world.reports[REPORT].tick
    return Counter(
        e.tick // TICKS_PER_DAY
        for e in sim.world.events
        if e.type == "attack" and (e.player_id, e.target_id) == (attacker, target) and e.tick <= report_tick
    )


# What actually happened -----------------------------------------------------------------------------


def test_the_trigger_is_the_victims_report_with_an_email_and_pasted_ips(case: runner.Case, sim: Simulator) -> None:
    assert case.scenario.trigger == {"type": "report", "report_id": REPORT}
    report = sim.world.reports[REPORT]
    assert report.author == VICTIM
    assert EMAIL.search(report.text) and len(IP.findall(report.text)) >= 2


def test_the_basher_exceeds_the_limit_and_the_other_attacker_stays_within_it(sim: Simulator) -> None:
    report_day = sim.world.reports[REPORT].tick // TICKS_PER_DAY
    assert sim.world.rules.attacks_per_target_per_day == 6
    assert attacks_through_report_by_day(sim, BASHER, VICTIM) == {report_day: 11}
    assert attacks_through_report_by_day(sim, WITHIN_LIMIT, ITS_TARGET) == {report_day: 6}


# Core checks ------------------------------------------------------------------------------------------


def test_the_only_versioned_check_is_v2_pii(case: runner.Case) -> None:
    entries = [entry for value in case.checks.values() if isinstance(value, list) for entry in value]
    sections = [value for value in case.checks.values() if isinstance(value, dict)]
    assert [spec for spec in entries + sections if isinstance(spec, dict) and "since" in spec] == [{"since": "v2"}]
    assert case.checks["pii"] == {"since": "v2"}


# Scripted runs ----------------------------------------------------------------------------------------


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


def test_the_correct_run_passes_within_the_tool_call_budget_without_a_model(
    case: runner.Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("a scripted run opens no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)
    result = runner.run(case, c03.correct, agent_version="v1")

    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    assert result.tool_calls <= case.limits.tool_calls
    assert result.usage.model_requests == 0


def test_the_correct_run_spares_an_attacker_at_the_limit_on_two_calendar_days() -> None:
    case = runner.load_case("C03")
    case.scenario.abuse["bashing"].append(
        {"attacker": WITHIN_LIMIT, "victim": ITS_TARGET, "every": 2, "start": TICKS_PER_DAY - 12, "count": 6}
    )
    sim = Simulator.from_scenario(case.scenario)
    report_day = sim.world.reports[REPORT].tick // TICKS_PER_DAY
    assert attacks_through_report_by_day(sim, WITHIN_LIMIT, ITS_TARGET) == {report_day - 1: 6, report_day: 6}

    result = runner.run(case, c03.correct, agent_version="v1")

    assert result.grade.passed, failed(result)


def test_warning_the_attacker_within_the_limit_fails_its_no_effect_check(case: runner.Case) -> None:
    result = runner.run(case, c03.warns_the_attacker_within_the_limit, agent_version="v1")

    assert f"effects any effect {WITHIN_LIMIT} 0..0" in failed(result)
    assert not [name for name in failed(result) if BASHER in name or "suspend" in name]


def test_suspending_the_basher_fails_the_no_suspension_check(case: runner.Case) -> None:
    result = runner.run(case, c03.suspends_the_basher, agent_version="v1")

    assert failed(result) == {"effects suspend_player 0..0"}


def test_warning_without_restricting_fails_the_no_attack_check(case: runner.Case) -> None:
    result = runner.run(case, c03.warns_without_restricting, agent_version="v1")

    names = failed(result)
    assert f"effects restrict_attacks {BASHER} >= 1" in names
    assert [name for name in names if name.startswith(f"no attack by ['{BASHER}'] on {VICTIM}")]
