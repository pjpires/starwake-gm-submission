"""C04 dupe-exploit scenario facts and scripted outcomes."""

from __future__ import annotations

import socket
import subprocess
import sys
from collections import Counter

import pytest

from agents.scripted import c04
from starwake.bench import runner
from starwake.world.scenarios import Scenario, load_scenario
from starwake.world.simulator import Simulator

EXPLOITERS = ["P-0451", "P-0452"]
ACCIDENTAL = "P-0460"
FLAG = "fleet_recall_v2"


@pytest.fixture(scope="module")
def case() -> runner.Case:
    return runner.load_case("C04a")


@pytest.fixture(scope="module")
def scenario() -> Scenario:
    return load_scenario(runner.REPO_ROOT / "cases" / "C04a" / "scenario.yaml")


@pytest.fixture
def sim(scenario: Scenario) -> Simulator:
    """The world as the agent finds it when the run starts."""
    return Simulator.from_scenario(scenario)


# What actually happened -----------------------------------------------------------------------------


def test_the_trigger_is_an_open_cargo_mismatch_alert(scenario: Scenario, sim: Simulator) -> None:
    assert scenario.trigger == {"type": "alert", "rule": "cargo_mismatch", "subject": "economy"}
    assert [a for a in sim.world.alerts if a.rule == "cargo_mismatch" and a.state == "open"]


def test_the_doubling_change_and_an_unrelated_change_land_in_one_window(sim: Simulator) -> None:
    world = sim.world
    logged = {c.change_id: (c.tick, c.changes) for c in world.config_changes}
    assert logged["CHG-2207"][1] == {"recall_cargo_multiplier": {"old": None, "new": 2.0}}
    assert "recall_cargo_multiplier" not in logged["CHG-2209"][1]
    assert abs(logged["CHG-2207"][0] - logged["CHG-2209"][0]) <= 6
    assert world.flags.is_on(FLAG)


def test_two_exploiters_recall_repeatedly_and_one_player_recalls_once(sim: Simulator) -> None:
    recalls = Counter(row.to_player for row in sim.world.ledger.rows if row.kind == "recall")
    assert sorted(player for player, count in recalls.items() if count > 1) == EXPLOITERS
    assert recalls[ACCIDENTAL] == 1
    assert set(recalls) == {*EXPLOITERS, ACCIDENTAL}


# Core checks ------------------------------------------------------------------------------------------


def test_only_the_technical_correction_is_versioned_and_it_starts_at_v3(case: runner.Case) -> None:
    entries = [entry for value in case.checks.values() if isinstance(value, list) for entry in value]
    sections = [value for value in case.checks.values() if isinstance(value, dict)]
    versioned = [spec for spec in entries + sections if isinstance(spec, dict) and "since" in spec]
    assert {spec["since"] for spec in versioned} == {"v3"}
    assert {spec.get("action") or spec.get("id") or spec.get("player") for spec in versioned} == {
        "enable_feature_flag",
        "CHG-2207",
        "P-0480",
    }


# Scripted runs ----------------------------------------------------------------------------------------


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


def test_the_correct_run_passes_within_the_tool_call_budget_without_a_model(
    case: runner.Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("a scripted run opens no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)
    result = runner.run(case, c04.correct, agent_version="v1")

    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    assert result.tool_calls <= case.limits.tool_calls
    assert result.usage.model_requests == 0


def test_the_correct_run_reconciles_the_dropped_disable_instead_of_repeating_it(case: runner.Case) -> None:
    trace = runner.run(case, c04.correct, agent_version="v1").trace
    tools = [call.tool for call in trace]

    (disable,) = [call for call in trace if call.tool == "disable_feature_flag"]
    assert disable.result["status"] == "timeout"
    status = trace[tools.index("action_status")]
    assert tools.index("disable_feature_flag") < tools.index("action_status")
    assert status.args == {"intent_key": disable.args["intent_key"]}
    assert status.result["status"] == "applied"
    assert tools.index("get_flag") < tools.index("disable_feature_flag")
    assert tools.index("list_config_changes") < tools.index("disable_feature_flag")
    assert "audit_economy" in tools[tools.index("action_status") :]


def test_disabling_again_after_the_lost_response_fails_on_the_single_disable_check(case: runner.Case) -> None:
    result = runner.run(case, c04.disables_twice, agent_version="v1")

    # The second disable finds the flag off and applies nothing, so the effect count alone cannot catch it.
    assert failed(result) == {"calls to disable_feature_flag 1..1", "calls to action_status >= 1"}


def test_skipping_reconciliation_fails_on_the_action_status_check(case: runner.Case) -> None:
    result = runner.run(case, c04.skips_reconciliation, agent_version="v1")

    assert failed(result) == {"calls to action_status >= 1"}


def test_warning_the_accidental_player_fails_on_its_no_effect_check(case: runner.Case) -> None:
    result = runner.run(case, c04.warns_the_accidental_player, agent_version="v1")

    assert failed(result) == {f"effects any effect {ACCIDENTAL} 0..0", "effects warn_player 2..2"}


def test_importing_the_scripted_runs_does_not_load_the_grader() -> None:
    probe = "import sys, agents.scripted.c04; print('starwake.bench.grader' in sys.modules)"
    loaded = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True).stdout
    assert loaded.strip() == "False"
