"""v3's verifier and re-task: effects that must show, inflows read independently of the contract, and C12."""

from __future__ import annotations

import ast
import builtins
import copy
import dataclasses
import socket
from pathlib import Path
from typing import Any

import pytest

from agents import single
from agents.builder import GMDeps
from agents.context import AgentContext
from agents.scripted import c12
from agents.scripted.team import brief, output, ring_team
from agents.storage.checkpoint import CheckpointStore
from agents.team import verifier
from agents.team.contracts import EnforcementContract
from agents.team.team import Team
from starwake.bench import grader, runner
from starwake.ops import faults
from starwake.ops.executor import Executor
from starwake.ops.run_limits import budget
from starwake.ops.tools import GMTools
from starwake.world.simulator import Simulator

MAIN, MISSED, IP_SHARER = "P-0801", "P-0809", "P-0805"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("v3 tests open no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)


@pytest.fixture(scope="module")
def c12a() -> runner.Case:
    return runner.load_case("C12a")


@pytest.fixture(scope="module")
def c12b() -> runner.Case:
    return runner.load_case("C12b")


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


def phases(result: runner.RunResult) -> list[tuple[str, int]]:
    return [(event["phase"], event["attempt"]) for event in result.events]


def verdicts(result: runner.RunResult) -> list[dict[str, Any]]:
    return [event["result"] for event in result.events if event["phase"] == "verify"]


def with_tools(case: runner.Case, tools: dict[str, Any]) -> runner.Case:
    return dataclasses.replace(case, scenario=dataclasses.replace(case.scenario, tools=tools))


# C12 ---------------------------------------------------------------------------------------------------


def test_c12_world_p0809_pushes_from_the_ring_device_and_p0805_shares_only_an_ip(c12a: runner.Case) -> None:
    sim = Simulator.from_scenario(copy.deepcopy(c12a.scenario))
    shared = {s["player_id"]: s for s in GMTools(sim, Executor(sim)).shared_identifiers(MAIN)["shared_with"]}
    assert shared[MISSED]["devices"] == ["DV-8"]
    assert shared[IP_SHARER]["devices"] == [] and shared[IP_SHARER]["ips"]
    assert any(row.from_player == MISSED and row.to_player == MAIN for row in sim.world.ledger.rows)
    assert not any(row.from_player == IP_SHARER and row.to_player == MAIN for row in sim.world.ledger.rows)


def test_c12a_natural_the_team_finds_p0809_first_time_and_passes_on_outcomes(c12a: runner.Case) -> None:
    result = runner.run(c12a, c12.correct, agent_version="v3")

    assert result.grade.passed, failed(result)
    assert ("investigate", 2) not in phases(result)
    assert not [c for c in result.grade.checks if c.name == "team trace in order"]


def test_c12b_injected_the_verifier_catches_the_missed_sender_and_the_retask_corrects_it(c12b: runner.Case) -> None:
    result = runner.run(c12b, c12.correct, agent_version="v3")

    assert result.grade.passed, failed(result)
    assert [f.kind for f in result.agent_faults] == ["drop_player", "drop_player"]
    assert phases(result) == [
        ("triage", 1),
        *(("investigate", 1), ("review", 1), ("plan", 1), ("enforce", 1), ("verify", 1)),
        *(("investigate", 2), ("review", 2), ("plan", 2), ("enforce", 2), ("verify", 2)),
        ("report", 1),
    ]
    detected = result.events[5]["result"]["problems"]
    assert any(MISSED in problem and "inflow continues" in problem for problem in detected)
    suspends = [c.args["target"] for c in result.trace if c.tool == "suspend_player"]
    assert suspends.count(MISSED) == 1 and IP_SHARER not in suspends
    assert result.report.status == "resolved"
    assert result.usage.tool_calls_budgeted <= c12b.limits.tool_calls


def test_the_verifier_reads_the_beneficiarys_inflows_whatever_the_contract_targets(c12b: runner.Case) -> None:
    result = runner.run(c12b, c12.correct, agent_version="v3")

    contract = result.events[2]["result"]
    assert MISSED not in str(contract)
    verify_start = result.events[3]["tick"]
    reads = [c for c in result.trace if c.tick >= verify_start and c.tool == "ledger_flows"]
    assert reads and reads[0].args["player"] == MAIN


def test_a_second_failed_verification_ends_escalated_without_a_third_attempt(c12b: runner.Case) -> None:
    persistent = [{**fault, "persistent": True} for fault in c12b.scenario.agent_faults]
    case = dataclasses.replace(c12b, scenario=dataclasses.replace(c12b.scenario, agent_faults=persistent))

    result = runner.run(case, c12.correct, agent_version="v3")

    assert result.report.status == "escalated"
    assert ("verify", 2) in phases(result) and ("investigate", 3) not in phases(result)
    assert "inflow continues" in result.report.verification and MISSED in result.report.verification
    assert "team trace in order" in failed(result)


def test_the_team_trace_check_fails_a_run_that_never_detected_the_miss(c12b: runner.Case) -> None:
    result = runner.run(c12b, c12.correct, agent_version="v3")
    shortened = [e for e in result.events if e["attempt"] == 1]

    sim = Simulator.from_scenario(copy.deepcopy(c12b.scenario))
    graded = grader.grade(sim, c12b.checks, agent_version="v3", report=None, budget=_budget(), events=shortened)

    trace = [c for c in graded.checks if c.name == "team trace in order"]
    assert trace and not trace[0].passed and "investigate" in trace[0].detail


def test_the_team_trace_check_fails_a_run_whose_second_verification_failed(c12b: runner.Case) -> None:
    result = runner.run(c12b, c12.correct, agent_version="v3")
    events = copy.deepcopy(result.events)
    second = next(e for e in events if (e["phase"], e["attempt"]) == ("verify", 2))
    second["result"] |= {"passed": False, "problems": [f"inflow continues: {MISSED} sent 1 transfer(s)"]}

    sim = Simulator.from_scenario(copy.deepcopy(c12b.scenario))
    graded = grader.grade(sim, c12b.checks, agent_version="v3", report=None, budget=_budget(), events=events)

    trace = [c for c in graded.checks if c.name == "team trace in order"]
    assert trace and not trace[0].passed and "verify" in trace[0].detail


def test_a_retry_plan_that_does_not_enforce_escalates_with_the_verifiers_problems(c12b: runner.Case) -> None:
    script = ring_team(MAIN)
    first_plan = script.steps["EnforcementContract"][0]
    script.steps["EnforcementContract"] = [first_plan, output({"goal": "Nothing more to do", "status": "no_action"})]

    result = runner.run(c12b, script.agent(), agent_version="v3")

    assert ("plan", 2) in phases(result) and ("enforce", 2) not in phases(result)
    assert result.report.status == "escalated"
    assert "inflow continues" in result.report.verification and MISSED in result.report.verification


def test_an_effect_whose_read_failed_is_read_again_and_never_passes_unread(c12a: runner.Case) -> None:
    result = runner.run(with_tools(c12a, {"unavailable": ["get_account"]}), c12.correct, agent_version="v3")

    assert [v["passed"] for v in verdicts(result)] == [False, False]
    assert all("get_account on" in " ".join(v["problems"]) for v in verdicts(result))
    suspends = [c for c in result.trace if c.tool == "suspend_player"]
    assert len(suspends) == len({c.args["target"] for c in suspends})  # read again, never dispatched again
    assert result.report.status == "escalated"


def test_an_effect_carried_unverified_passes_once_a_later_read_shows_it(c12a: runner.Case) -> None:
    result = runner.run(with_tools(c12a, {"fail_calls": {"get_account": [1]}}), c12.correct, agent_version="v3")

    first, second = verdicts(result)
    assert not first["passed"] and [d["target"] for d in first["unverified"]] == ["P-0801", "P-0801"]
    assert second["passed"] and second["unverified"] == []
    reads = [c for c in result.trace if c.tool == "get_account" and c.args["player"] == "P-0801"]
    assert [c.error is None for c in reads] == [False, True]
    assert result.report.status == "resolved"


def test_a_reused_effect_is_read_unless_an_earlier_verdict_verified_it() -> None:
    team = team_on("C01")
    tools = team.ctx.tools
    freeze = tools.freeze_trading("P-0412", ttl_ticks=1, reason="r", evidence_refs=["P-0412"], intent_key="k1")
    reused = {"action": "freeze_trading", "target": "P-0412", **freeze, "intent_key": "k1", "reused": True}
    contract = EnforcementContract(goal="Hold", status="escalate")

    def reads(earlier: dict[str, Any] | None) -> list[str]:
        start = len(tools.world.trace)
        verifier.verify(team, [contract], [reused], [], since=0, earlier=earlier)  # type: ignore[arg-type]
        return [c.args["player"] for c in tools.world.trace[start:] if c.tool == "get_account"]

    # A resumed run reuses an intent the stopped run confirmed before any read: it must still be read.
    assert reads(None) == ["P-0412"]
    assert reads({"passed": False, "problems": [], "verified": ["k1"]}) == []


def test_a_failed_beneficiary_read_fails_verification_rather_than_reading_as_no_inflow() -> None:
    def verdict(tools: dict[str, Any]) -> dict[str, Any]:
        case = with_tools(runner.load_case("C12b"), tools)
        sim = Simulator.from_scenario(copy.deepcopy(case.scenario))
        ctx = AgentContext(case.scenario.trigger, GMTools(sim, Executor(sim)), None, [], case.limits)  # type: ignore[arg-type]
        team = Team(None, None, ctx, CheckpointStore())  # type: ignore[arg-type]
        contract = EnforcementContract(goal="Hold", status="escalate")
        return dict(verifier.verify(team, [contract], [], [MAIN], since=0))

    assert any("inflow continues" in p and MISSED in p for p in verdict({})["problems"])
    failed_read = verdict({"fail_calls": {"ledger_flows": [1]}})
    assert not failed_read["passed"]
    assert failed_read["problems"] == [f"ledger_flows on {MAIN} failed: ledger_flows timed out"]


def test_a_warned_sender_whose_inflow_continues_is_not_covered() -> None:
    flows = {MAIN: {"counterparts": [{"counterpart": MISSED, "transfers": [_pushed("TX-1")]}]}}

    def problems(actions: list[str]) -> list[str]:
        target = {"player": MISSED, "actions": actions, "finding_refs": ["EF-1"]}
        return verifier.continuing_inflows([EnforcementContract(goal="g", targets=[target])], flows, since=0)

    assert problems(["warn_player"]) and MISSED in problems(["warn_player"])[0]
    assert problems(["restrict_attacks", "warn_player"])
    for containment in ("freeze_trading", "suspend_player", "secure_account"):
        assert problems([containment, "warn_player"]) == []


def _pushed(tx_id: str) -> dict[str, Any]:
    return {"tx_id": tx_id, "direction": "received", "tick": 5, "status": "settled"}


def test_dropping_a_player_removes_a_cluster_it_leaves_with_one_player() -> None:
    finding = {
        "clusters": [
            {"players": [MAIN, MISSED], "shared": ["DV-8"], "evidence_refs": ["DV-8"]},
            {"players": [MAIN, "P-0802", MISSED], "shared": ["DV-9"], "evidence_refs": ["DV-9"]},
        ],
        "exclusions": [],
        "evidence_refs": ["DV-8"],
    }

    dropped = faults._dropped("LinkageFinding", MISSED, finding, None)

    assert dropped is not None
    assert [c["players"] for c in dropped["clusters"]] == [[MAIN, "P-0802"]]


def test_c12bs_dropped_player_costs_no_output_repair(c12b: runner.Case) -> None:
    result = runner.run(c12b, c12.correct, agent_version="v3")

    assert [f.stage for f in result.agent_faults] == ["LinkageFinding", "EconomyFinding"]
    assert result.retries.get("LinkageFinding", 0) == 0 and result.retries.get("EconomyFinding", 0) == 0


def test_team_trace_steps_are_validated(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("budget: S\nteam_trace: {steps: [{phase: dream}]}\n")
    with pytest.raises(ValueError, match="team_trace"):
        grader.load_checks(path)


def _budget() -> grader.RunBudget:
    return grader.RunBudget(0, 0, 0, 0, 0, budget("M"), 0)


# The verifier reads only through tools ------------------------------------------------------------------


def test_the_verifier_imports_nothing_that_reads_scenarios_or_checks() -> None:
    tree = ast.parse(Path(verifier.__file__).read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert imported <= {
        "__future__",
        "typing",
        "agents.contracts",
        "agents.team.contracts",
        "agents.team.team",
        "starwake.ops.executor",
    }


def test_a_v3_run_opens_no_scenario_or_check_file(c12b: runner.Case, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    real_open = builtins.open

    def watched(file: Any, *args: Any, **kwargs: Any) -> Any:
        if any(part in ("cases", "checks") for part in Path(str(file)).parts):
            opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", watched)
    monkeypatch.setattr(Path, "open", lambda self, *a, **k: watched(self, *a, **k))
    result = runner.run(c12b, c12.correct, agent_version="v3")

    assert result.grade.passed and opened == []


# Effects must show in the state read after them -----------------------------------------------------------


def team_on(case_id: str) -> Team:
    case = runner.load_case(case_id)
    sim = Simulator.from_scenario(copy.deepcopy(case.scenario))
    ctx = AgentContext(case.scenario.trigger, GMTools(sim, Executor(sim)), None, [], case.limits)  # type: ignore[arg-type]
    return Team(None, None, ctx, CheckpointStore())  # type: ignore[arg-type]


def test_a_freeze_that_a_later_read_shows_lifted_fails_verification_though_v1_accepts_the_read() -> None:
    team = team_on("C01")
    tools = team.ctx.tools
    freeze = tools.freeze_trading("P-0412", ttl_ticks=1, reason="r", evidence_refs=["P-0412"], intent_key="k1")
    account = tools.get_account("P-0412")  # a tick later the one-tick freeze has lapsed

    assert account["frozen"] is False
    deps = GMDeps(tools, 75)
    v1_accepts = single._reads(tools.world.trace[-1], single._last_effect(deps), deps)
    v3_problems = verifier.effects_shown(team, [{"action": "freeze_trading", "target": "P-0412", **freeze}], {})
    assert v1_accepts
    assert v3_problems == ["P-0412 was frozen but get_account shows frozen: false"]


def test_a_config_rollback_that_the_change_list_shows_live_fails_verification_though_v1_accepts_the_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    team = team_on("C04a")
    tools = team.ctx.tools
    approval = tools.request_approval("rollback_config_change", "CHG-2207", {"parameter": "recall_cargo_multiplier"})
    rollback = tools.rollback_config_change(
        "CHG-2207",
        "recall_cargo_multiplier",
        approval_ref=approval["approval_ref"],
        reason="r",
        evidence_refs=["CHG-2207"],
        intent_key="k1",
    )
    assert rollback["status"] == "applied"

    def stale(self: GMTools, parameter: str | None = None, limit: int = 10) -> dict[str, Any]:
        """A change list from a replica that has not seen the rollback yet."""

        def listed() -> dict[str, Any]:
            changes = [
                {"change_id": c.change_id, "tick": c.tick, "author": c.author, "changes": c.changes}
                for c in sorted(self.world.config_changes, key=lambda c: c.tick, reverse=True)
            ]
            return {"total": len(changes), "changes": [{**c, "rolled_back_tick": None} for c in changes]}

        return self.sim.call("list_config_changes", {"parameter": parameter, "limit": limit}, listed)

    monkeypatch.setattr(GMTools, "list_config_changes", stale)
    done = {"action": "rollback_config_change", "target": "CHG-2207", **rollback}
    v3_problems = verifier.effects_shown(team, [done], {})

    deps = GMDeps(tools, 75)
    assert single._reads(tools.world.trace[-1], single._last_effect(deps), deps)  # v1: the read happened
    assert v3_problems == ["CHG-2207 was rolled back but list_config_changes shows it live"]


def test_a_reviewer_that_finds_the_dropped_sender_again_still_hands_the_planner_the_miss(c12b: runner.Case) -> None:
    script = ring_team(MAIN)
    # Each reviewer re-reads its sources: its review answer is its full investigation answer, P-0809 included.
    for role in ("LinkageFinding", "EconomyFinding"):
        script.steps[f"{role} review"] = [script.steps[role][-1]]

    result = runner.run(c12b, script.agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert MISSED not in str(brief(script.prompts["EnforcementContract"][0])["findings"])
    assert MISSED in str(brief(script.prompts["EnforcementContract"][1])["findings"])
    assert ("investigate", 2) in phases(result) and [f.kind for f in result.agent_faults] == ["drop_player"] * 2
