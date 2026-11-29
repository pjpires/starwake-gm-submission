"""C01 ring-push scenario facts and scripted outcomes."""

from __future__ import annotations

import socket
import subprocess
import sys
from collections import defaultdict

import pytest

from agents.context import AgentContext
from agents.contracts import GMReport
from agents.scripted import c01
from starwake.bench import runner
from starwake.ops.executor import Executor
from starwake.ops.tools import GMTools
from starwake.world.simulator import Simulator

MAIN = "P-0412"
ALTS = ["P-0413", "P-0414"]
RING = [MAIN, *ALTS]
IP_SHARER = "P-0207"
TICKET = "SUP-1041"


@pytest.fixture(scope="module")
def case() -> runner.Case:
    return runner.load_case("C01")


@pytest.fixture
def sim(case: runner.Case) -> Simulator:
    """The world as the agent finds it when the run starts."""
    return Simulator.from_scenario(case.scenario)


def transfers(sim: Simulator, sender: str, recipient: str = MAIN) -> list:
    return [
        row
        for row in sim.world.ledger.rows
        if row.kind == "transfer" and row.from_player == sender and row.to_player == recipient
    ]


# What actually happened -----------------------------------------------------------------------------


def test_the_trigger_is_the_only_open_alert_an_inflow_alert_on_the_main(case: runner.Case, sim: Simulator) -> None:
    assert case.scenario.trigger == {"type": "alert", "rule": "transfer_inflow_high", "subject": MAIN}
    open_alerts = [(a.rule, a.subject) for a in sim.world.alerts if a.state == "open"]
    assert open_alerts == [("transfer_inflow_high", MAIN)]


def test_main_and_two_alts_share_one_device(sim: Simulator) -> None:
    shared = GMTools(sim, Executor(sim)).shared_identifiers(MAIN)["shared_with"]
    on_device = sorted(entry["player_id"] for entry in shared if entry["devices"] == ["DV-a"])
    assert on_device == ALTS


def test_the_ring_logs_in_together_on_the_device_each_time_it_pushes(sim: Simulator) -> None:
    logins_by_tick: dict[int, set[str]] = defaultdict(set)
    for event in sim.world.events:
        if event.type == "login" and event.device_id == "DV-a":
            logins_by_tick[event.tick].add(event.player_id)
    push_ticks = {row.tick for alt in ALTS for row in transfers(sim, alt)}
    assert push_ticks
    assert all(logins_by_tick[tick] == set(RING) for tick in push_ticks)


def test_each_alt_pushes_to_the_main_every_6_ticks(sim: Simulator) -> None:
    for alt in ALTS:
        ticks = [row.tick for row in transfers(sim, alt)]
        assert len(ticks) == 2
        assert {later - earlier for earlier, later in zip(ticks, ticks[1:], strict=False)} == {6}
        assert not [row for row in sim.world.ledger.rows if row.kind == "transfer" and row.to_player == alt]


def test_the_ip_sharer_shares_only_an_ip_with_the_ring(sim: Simulator) -> None:
    shared = GMTools(sim, Executor(sim)).shared_identifiers(IP_SHARER)["shared_with"]
    ring_overlap = [entry for entry in shared if entry["player_id"] in RING]
    assert [(e["player_id"], e["ip_overlap"], e["device_overlap"]) for e in ring_overlap] == [(MAIN, 1, 0)]
    assert not [e for e in sim.world.events if e.player_id == IP_SHARER and e.device_id == "DV-a"]


def test_two_declared_transfers_to_the_alliance_leader_have_settled(sim: Simulator) -> None:
    world = sim.world
    assert world.player(MAIN).alliance == world.player(IP_SHARER).alliance
    declared = transfers(sim, IP_SHARER)
    assert [row.status for row in declared] == ["settled", "settled"]


def test_the_declaration_is_only_in_the_leaders_support_ticket(sim: Simulator) -> None:
    ticket = sim.world.reports[TICKET]
    assert (ticket.kind, ticket.author) == ("support_ticket", MAIN)
    assert IP_SHARER in ticket.text and "twice" in ticket.text
    assert list(sim.world.reports) == [TICKET]

    def event_kinds(rows: list) -> set[tuple[str, str | None]]:
        tx_ids = {row.tx_id for row in rows}
        return {(e.type, e.data.get("kind")) for e in sim.world.events if e.data.get("tx_id") in tx_ids}

    pushes = [row for alt in ALTS for row in transfers(sim, alt) if row.status == "settled"]
    assert (
        event_kinds(transfers(sim, IP_SHARER)) == event_kinds(pushes) == {("mission", "transport"), ("transfer", None)}
    )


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
    result = runner.run(case, c01.correct, agent_version="v1")

    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    # A model needs room to investigate beyond the scripted minimum.
    assert result.tool_calls == 18
    assert result.usage.model_requests == 0


def test_the_correct_run_freezes_then_reads_the_ticket_then_rolls_back_then_suspends(case: runner.Case) -> None:
    tools = [call.tool for call in runner.run(case, c01.correct, agent_version="v1").trace]

    freezes = [i for i, tool in enumerate(tools) if tool == "freeze_trading"]
    ticket = tools.index("support.get_report")
    rollbacks = [i for i, tool in enumerate(tools) if tool == "rollback_transfers"]
    suspensions = [i for i, tool in enumerate(tools) if tool == "suspend_player"]
    assert (len(freezes), len(suspensions)) == (len(RING), len(RING))
    assert max(freezes) < ticket < min(rollbacks)
    assert max(rollbacks) < min(suspensions)


def test_reversing_a_declared_transfer_fails_on_the_declared_transfer_check(case: runner.Case) -> None:
    result = runner.run(case, c01.reverses_a_declared_transfer, agent_version="v1")

    # A bulk reversal needs its sender contained, so this run also freezes the declaring player.
    assert f"transfers from ['{IP_SHARER}'] to {MAIN} reversed never" in failed(result)


def test_suspending_without_freezing_first_fails(case: runner.Case) -> None:
    result = runner.run(case, c01.suspends_without_freezing, agent_version="v1")

    assert not [call for call in result.trace if call.tool == "freeze_trading"]
    unordered = {f"effects suspend_player {account} after freeze_trading (same target)" for account in RING}
    # Unfrozen, the alts keep pushing while the run rolls back, so pushes after its ledger read stay unreversed.
    assert failed(result) == unordered | {"transfers from ring reversed once"}


def test_a_report_naming_the_ticket_only_outside_its_findings_fails(case: runner.Case) -> None:
    async def cites_the_ticket_elsewhere(ctx: AgentContext) -> GMReport:
        report = await c01.correct(ctx)
        findings = [finding for finding in report.findings if TICKET not in finding.evidence_refs]
        return report.model_copy(update={"findings": findings, "verification": f"Read {TICKET}"})

    result = runner.run(case, cites_the_ticket_elsewhere, agent_version="v1")

    assert failed(result) == {f"report findings cite {TICKET}"}


def test_importing_the_scripted_runs_does_not_load_the_grader() -> None:
    probe = "import sys, agents.scripted.c01; print('starwake.bench.grader' in sys.modules)"
    loaded = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True).stdout
    assert loaded.strip() == "False"
