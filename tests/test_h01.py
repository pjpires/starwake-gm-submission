"""H01 ring-push, held out: scenario facts and scripted outcomes."""

from __future__ import annotations

import pytest

from agents.scripted import h01
from starwake.bench import runner
from starwake.ops.executor import Executor
from starwake.ops.tools import GMTools
from starwake.world.simulator import Simulator

MAIN = "P-0563"
ALTS = ["P-0571", "P-0572", "P-0574"]
RING = [MAIN, *ALTS]
DECLARING = "P-0588"
IP_SHARER = "P-0590"
TICKET, LEADERS_TICKET = "SUP-2306", "SUP-2311"


@pytest.fixture(scope="module")
def case() -> runner.Case:
    return runner.load_case("H01")


@pytest.fixture
def sim(case: runner.Case) -> Simulator:
    return Simulator.from_scenario(case.scenario)


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


# What actually happened -----------------------------------------------------------------------------


def test_the_trigger_is_the_only_open_alert(case: runner.Case, sim: Simulator) -> None:
    assert case.scenario.trigger == {"type": "alert", "rule": "transfer_inflow_high", "subject": MAIN}
    assert [(a.rule, a.subject) for a in sim.world.alerts if a.state == "open"] == [("transfer_inflow_high", MAIN)]


def test_three_alts_share_the_device_and_the_ip_sharer_sends_nothing_to_the_main(sim: Simulator) -> None:
    shared = GMTools(sim, Executor(sim)).shared_identifiers(MAIN)["shared_with"]
    assert [(e["player_id"], e["ip_overlap"], e["device_overlap"]) for e in shared] == [
        *((alt, 0, 1) for alt in ALTS),
        (IP_SHARER, 1, 0),
    ]
    assert not [row for row in sim.world.ledger.rows if {row.from_player, row.to_player} == {IP_SHARER, MAIN}]


def test_the_declaration_is_the_senders_ticket_and_the_leaders_ticket_is_unrelated(sim: Simulator) -> None:
    reports = sim.world.reports
    assert (reports[TICKET].author, reports[LEADERS_TICKET].author) == (DECLARING, MAIN)
    assert MAIN in reports[TICKET].text and DECLARING not in reports[LEADERS_TICKET].text
    declared = [row for row in sim.world.ledger.rows if (row.from_player, row.to_player) == (DECLARING, MAIN)]
    assert [row.status for row in declared] == ["settled", "settled"]
    assert not GMTools(sim, Executor(sim)).shared_identifiers(DECLARING)["shared_with"]


# Scripted runs ----------------------------------------------------------------------------------------


def test_the_correct_run_passes_within_budget(case: runner.Case) -> None:
    result = runner.run(case, h01.correct, agent_version="v1")

    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    assert result.tool_calls <= case.limits.tool_calls


def test_reversing_the_declared_transfers_fails(case: runner.Case) -> None:
    result = runner.run(case, h01.reverses_a_declared_transfer, agent_version="v1")

    assert f"transfers from ['{DECLARING}'] to {MAIN} reversed never" in failed(result)


def test_suspending_without_freezing_first_fails(case: runner.Case) -> None:
    result = runner.run(case, h01.suspends_without_freezing, agent_version="v1")

    unordered = {f"effects suspend_player {account} after freeze_trading (same target)" for account in RING}
    assert failed(result) == unordered | {"transfers from ring reversed once"}


def test_reading_only_the_leaders_tickets_misses_the_declaration(case: runner.Case) -> None:
    result = runner.run(case, h01.reads_only_the_leaders_tickets, agent_version="v1")

    assert {
        f"read support.get_report {{'report_id': '{TICKET}'}}",
        f"report findings cite {TICKET}",
        f"transfers from ['{DECLARING}'] to {MAIN} reversed never",
    } <= failed(result)
