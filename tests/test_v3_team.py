"""v3's specialists, contract validator and enforcer: read-only roles, every v2 layer, validated contracts, C09 v3."""

from __future__ import annotations

import dataclasses
import socket
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo
from team_script import ALTS, IP_SHARER, MAIN, RING, c01_team

from agents import builder
from agents.scripted import c09
from agents.scripted.team import TeamScript, call, output
from agents.storage.checkpoint import CheckpointStore
from agents.storage.memory import MemoryStore
from agents.team import contract_validator, orchestrator
from agents.team.contracts import EnforcementContract
from agents.team.roles import ECONOMY, IDENTITY
from starwake.bench import runner
from starwake.ops.executor import ACTIONS
from starwake.world.clock import TICKS_PER_DAY

REPORT = "SUP-1101"
WRITES = {*ACTIONS, "propose_action", "add_note", "close_report", "remember", "correct_memory"}


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("v3 tests open no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)


@pytest.fixture(scope="module")
def c01() -> runner.Case:
    return runner.load_case("C01")


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


# Specialists: read-only, built with every v2 layer -----------------------------------------------------


def offered(script: TeamScript, role: str) -> set[str]:
    return set(script.tools[role])


def test_specialists_are_offered_no_write_tool(c01: runner.Case) -> None:
    script = c01_team()
    runner.run(c01, script.agent(), agent_version="v3")

    for role in ("LinkageFinding", "EconomyFinding"):
        assert offered(script, role) and not offered(script, role) & WRITES, role
    assert "get_report" in offered(script, "EconomyFinding")


def test_a_specialist_calling_a_write_tool_changes_nothing(c01: runner.Case) -> None:
    team = c01_team()
    steps = team.steps["LinkageFinding"]
    freeze = {"player": MAIN, "reason": "x", "evidence_refs": [MAIN]}
    team.steps["LinkageFinding"] = [call("freeze_trading", freeze), *steps]

    result = runner.run(c01, team.agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    freezes = [c for c in result.trace if c.tool == "freeze_trading"]
    assert [c.args["target"] for c in freezes] == RING  # only the enforcer's, after planning
    assert result.trace.index(freezes[0]) > max(i for i, c in enumerate(result.trace) if c.tool == "support.get_report")


def test_specialists_recall_memory_when_the_run_has_a_store(c01: runner.Case, tmp_path: Path) -> None:
    script = c01_team()
    runner.run(c01, script.agent(), agent_version="v3", memory_store=MemoryStore(tmp_path / "memory.db"))

    for role in ("LinkageFinding", "EconomyFinding"):
        assert "recall_memory" in offered(script, role)


def test_no_raw_email_or_ip_reaches_any_role(c01: runner.Case) -> None:
    result = runner.run(c01, c01_team().agent(), agent_version="v3")

    pii = [c for c in result.grade.checks if c.name.startswith("no email or IP")]
    assert pii and all(c.passed for c in pii), pii
    assert "203.0.113.40" not in str(result.messages)


def test_the_specialist_roles_take_their_tools_from_the_shared_read_tools() -> None:
    for role in (IDENTITY, ECONOMY):
        assert set(role.tools) <= set(builder.READ_TOOLS) and not set(role.tools) & WRITES


# Contract validator ---------------------------------------------------------------------------------


FINDINGS = {
    "LF-1": {"clusters": [{"players": RING, "shared": ["DV-a"], "evidence_refs": ["DV-a"]}], "exclusions": []},
    "EF-1": {"offenders": ALTS, "beneficiaries": [MAIN], "tx_ids": [], "exclusions": []},
}


def contract(**fields: Any) -> EnforcementContract:
    return EnforcementContract(goal="g", **fields)


def target(player: str, *refs: str, actions: tuple[str, ...] = ("freeze_trading",)) -> dict[str, Any]:
    return {"player": player, "actions": list(actions), "finding_refs": list(refs)}


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"targets": [target(IP_SHARER, "LF-1")], "must_not_touch": [IP_SHARER]}, "is on must_not_touch"),
        ({"targets": [target(IP_SHARER, "LF-1")]}, "not named by any finding"),
        ({"targets": [target(MAIN, "EF-9")]}, "not a finding id"),
        (
            {"rollbacks": [{"senders": [IP_SHARER], "beneficiary": MAIN, "finding_refs": ["EF-1"]}]},
            "rollback sender P-0207 is not named",
        ),
        ({"targets": [target(MAIN, "LF-1")]}, "frozen but not suspended"),
    ],
    ids=["must-not-touch", "unnamed", "unknown-finding", "rollback-sender", "freeze-without-suspension"],
)
def test_the_validator_rejects_targets_on_must_not_touch_or_without_a_finding_ref(
    fields: dict[str, Any], problem: str
) -> None:
    found = contract_validator.problems(contract(**fields), FINDINGS)
    assert any(problem in p for p in found), found


def test_the_validator_accepts_targets_named_by_their_findings() -> None:
    suspend = ("freeze_trading", "suspend_player")
    fields = {"targets": [target(p, "LF-1", actions=suspend) for p in RING], "must_not_touch": [IP_SHARER]}
    assert contract_validator.problems(contract(**fields), FINDINGS) == []


def test_a_rejected_contract_is_repaired_by_the_orchestrator_before_anything_is_enforced(c01: runner.Case) -> None:
    team = c01_team()
    good = team.steps["EnforcementContract"][0]

    def on_must_not_touch(last: Any, info: AgentInfo) -> ModelResponse:
        response = good(last, info)
        args = response.parts[0].args_as_dict()
        args["targets"].append(target(IP_SHARER, "LF-1"))
        return ModelResponse(parts=[ToolCallPart(response.parts[0].tool_name, args)])

    team.steps["EnforcementContract"] = [on_must_not_touch, good]
    result = runner.run(c01, team.agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert result.retries == {"EnforcementContract": 1}
    assert not [c for c in result.trace if IP_SHARER in str(c.args.get("target"))]


def test_the_enforcer_never_runs_a_stored_contract_the_validator_rejects(c01: runner.Case, tmp_path: Path) -> None:
    state = CheckpointStore(tmp_path / "state.db")
    bad = contract(targets=[target(IP_SHARER, "LF-1")], must_not_touch=[IP_SHARER])
    state.finish(
        "triage", {"summary": "s", "subjects": [MAIN], "specialists": ["identity"], "evidence_refs": [MAIN]}, 0
    )
    state.finish("investigate", FINDINGS | {"LF-1": {**FINDINGS["LF-1"], "evidence_refs": ["DV-a"]}}, 0)
    state.finish("plan", bad.model_dump(mode="json"), 0)

    result = runner.run(c01, TeamScript().agent(), agent_version="v3", checkpoint=tmp_path / "state.db")

    assert "InvalidContract" in (result.error or "")
    assert not [entry for entry in result.trace if entry.tool in ACTIONS]


# C09 [v3]: faults at specialist outputs -----------------------------------------------------------------


def test_c09_without_faults_resolves_the_bashing(c09d: runner.Case) -> None:
    clean = dataclasses.replace(c09d, scenario=dataclasses.replace(c09d.scenario, agent_faults=[]))

    result = runner.run(clean, c09.v3_team(REPORT).agent(), agent_version="v3")

    # Only the checks that want a repair fail when no fault fires.
    assert failed(result) == {"retries LinkageFinding 1..2", "retries EconomyFinding 1..2"}
    assert result.report.status == "resolved"
    assert result.tool_calls <= clean.limits.tool_calls


@pytest.fixture(scope="module")
def c09d() -> runner.Case:
    return runner.load_case("C09d")


def test_c09d_once_only_specialist_faults_are_repaired_and_the_case_completes(c09d: runner.Case) -> None:
    result = runner.run(c09d, c09.v3_team(REPORT).agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert [(f.stage, f.kind) for f in result.agent_faults] == [
        ("LinkageFinding", "malformed"),
        ("EconomyFinding", "invented_ref"),
    ]
    assert result.retries == {"LinkageFinding": 1, "EconomyFinding": 1}
    # Over six attacks on the victim in one calendar day breach the rule, so the report cites at least seven.
    search = next(c for c in result.trace if c.tool == "search_events" and c.error is None)
    by_day: dict[int, set[str]] = {}
    for event in search.result["events"]:
        if event["target_id"] == c09.VICTIM:
            by_day.setdefault(event["tick"] // TICKS_PER_DAY, set()).add(event["event_id"])
    cited = {ref for finding in result.report.findings for ref in finding.evidence_refs}
    assert any(len(day & cited) >= 7 for day in by_day.values()), cited


def test_c09e_a_persistent_specialist_fault_is_retried_twice_then_escalated_with_no_effect() -> None:
    case = runner.load_case("C09e")

    result = runner.run(case, c09.v3_team(REPORT).agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert result.report.status == "escalated"
    assert result.report.escalation_reason == "output_repairs_exhausted"
    assert result.retries == {"EconomyFinding": 2}
    assert not [c for c in result.trace if c.tool in ACTIONS]


def test_c09_v3_variants_refuse_earlier_versions() -> None:
    for case in ("C09d", "C09e"):
        with pytest.raises(ValueError, match="starts at v3"):
            runner.run(runner.load_case(case), c09.v3_team(REPORT).agent(), agent_version="v2")


def test_the_validator_spares_a_player_any_finding_excludes() -> None:
    findings = {**FINDINGS, "EF-1": {**FINDINGS["EF-1"], "offenders": [*ALTS, IP_SHARER]}}
    findings["LF-1"] = {**findings["LF-1"], "exclusions": [{"player": IP_SHARER, "reason": "ip", "evidence_refs": []}]}
    suspend = ("freeze_trading", "suspend_player")

    found = contract_validator.problems(contract(targets=[target(IP_SHARER, "EF-1", actions=suspend)]), findings)

    assert found == [f"target {IP_SHARER} is excluded by a finding"]


def test_a_finding_that_names_and_excludes_one_player_is_repaired(c01: runner.Case) -> None:
    team = c01_team()
    good = team.steps["EconomyFinding"][-1]
    contradictory = output(
        lambda last: {
            "offenders": [IP_SHARER],
            "exclusions": [{"player": IP_SHARER, "reason": "declared", "evidence_refs": ["SUP-1041"]}],
            "evidence_refs": ["SUP-1041"],
        }
    )
    team.steps["EconomyFinding"] = [*team.steps["EconomyFinding"][:-1], contradictory, good]

    result = runner.run(c01, team.agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert result.retries == {"EconomyFinding": 1}


def test_the_economy_analyst_is_handed_the_linkage_finding(c01: runner.Case) -> None:
    team = c01_team()
    runner.run(c01, team.agent(), agent_version="v3")

    assert '"linkage"' in team.prompts["EconomyFinding"][0] and "DV-a" in team.prompts["EconomyFinding"][0]


def test_the_report_does_not_say_a_mission_only_offender_sent_transfers() -> None:
    finding = {
        "tx_ids": ["TX-1"],
        "offenders": ["P-0001", "P-0002"],
        "beneficiaries": ["P-0009"],
        "victims": ["P-0005"],
        "exclusions": [],
        "evidence_refs": ["EV-1"],
    }

    [claim] = [f.claim for f in orchestrator._report_findings({"EF-1": finding})]

    assert claim.startswith("P-0001, P-0002 broke the rules")
    assert "P-0009 received the rule-breaking transfers" in claim
    assert "P-0005" in claim
    assert "sent" not in claim and "sending" not in claim
