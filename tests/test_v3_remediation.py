"""v3's remediation specialist on C04: roll back the change behind the defect only under approval, re-enable the
flag, and prove recalls return their cargo; C04b: the rollback is denied, the flag stays off and the run escalates."""

from __future__ import annotations

import copy
import socket
from pathlib import Path
from typing import Any

import pytest

from agents.context import AgentContext
from agents.scripted import c04
from agents.scripted.team import brief, output
from agents.storage.checkpoint import CheckpointStore
from agents.team import contract_validator, enforcer, verifier
from agents.team.contracts import EnforcementContract
from agents.team.prompts import PLAN_PROMPT
from agents.team.roles import REMEDIATION
from agents.team.team import Team
from starwake.bench import grader, runner
from starwake.ops.executor import ACTIONS, Executor
from starwake.ops.tools import GMTools
from starwake.world.simulator import Simulator

CHANGE, DECOY, FLAG, PARAMETER = "CHG-2207", "CHG-2209", "fleet_recall_v2", "recall_cargo_multiplier"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("v3 tests open no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)


@pytest.fixture(scope="module")
def c04_case() -> runner.Case:
    return runner.load_case("C04a")


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


def calls(result: runner.RunResult, tool: str) -> list:
    return [c for c in result.trace if c.tool == tool]


# The remediation specialist ---------------------------------------------------------------------------


def test_the_team_is_told_it_is_the_rulebooks_remediation_team() -> None:
    assert "exploits" in REMEDIATION.prompt and "remediation team" in REMEDIATION.prompt
    assert "remediation team" in PLAN_PROMPT.split("- systems:")[1].split("- must_not_touch")[0]


def test_remediation_reads_flags_and_the_change_log_and_is_offered_no_write() -> None:
    assert {"get_flag", "list_config_changes"} <= set(REMEDIATION.tools)
    assert not set(REMEDIATION.tools) & {*ACTIONS, "propose_action", "remember", "correct_memory"}
    assert not REMEDIATION.support


FINDINGS = {
    "RF-1": {
        "change_id": CHANGE,
        "parameter": PARAMETER,
        "flag": FLAG,
        "unrelated": [DECOY],
        "evidence_refs": [CHANGE],
    },
    "EF-1": {"offenders": ["P-0451"], "beneficiaries": [], "tx_ids": [], "exclusions": []},
}


def system(action: str, target: str, parameter: str | None = None) -> dict[str, Any]:
    return {"action": action, "target": target, "parameter": parameter, "finding_refs": ["RF-1"]}


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"systems": [system("rollback_config_change", DECOY, "chat_rate_limit")]}, "unrelated"),
        ({"systems": [system("rollback_config_change", CHANGE, "chat_rate_limit")]}, "must cite the parameter"),
        ({"systems": [system("disable_feature_flag", "other_flag")]}, "not the flag"),
        ({"systems": [system("enable_feature_flag", FLAG)]}, f"needs the rollback of {CHANGE}"),
        (
            {"targets": [{"player": "P-0451", "actions": ["warn_player"], "finding_refs": ["RF-1"]}]},
            "not named by any finding",
        ),
    ],
    ids=[
        "unrelated-change",
        "wrong-parameter",
        "other-flag",
        "enable-without-rollback",
        "player-from-remediation",
    ],
)
def test_the_validator_keeps_remediation_on_the_named_change_and_off_players(
    fields: dict[str, Any], problem: str
) -> None:
    found = contract_validator.problems(EnforcementContract(goal="g", **fields), FINDINGS)
    assert any(problem in p for p in found), found


def test_the_validator_accepts_re_enabling_the_flag_alongside_its_rollback() -> None:
    systems = [system("rollback_config_change", CHANGE, PARAMETER), system("enable_feature_flag", FLAG)]
    assert contract_validator.problems(EnforcementContract(goal="g", systems=systems), FINDINGS) == []


def test_the_enforcer_leaves_the_flag_off_when_the_contract_rolls_nothing_back(c04_case: runner.Case) -> None:
    sim = Simulator.from_scenario(copy.deepcopy(c04_case.scenario))
    ctx = AgentContext(c04_case.scenario.trigger, GMTools(sim, Executor(sim)), None, [], c04_case.limits)  # type: ignore[arg-type]
    team = Team(None, None, ctx, CheckpointStore())  # type: ignore[arg-type]
    contract = EnforcementContract(goal="g", systems=[system("enable_feature_flag", FLAG)])

    done = enforcer.execute(team, contract, {"RF-1": [CHANGE]})

    assert [(d["action"], d["status"]) for d in done] == [("enable_feature_flag", "skipped")]
    assert not [c for c in sim.world.trace if c.tool in ("enable_feature_flag", "request_approval")]


# C04a [v3] --------------------------------------------------------------------------------------------


def test_c04_v3_rolls_back_the_change_under_approval_then_re_enables_the_flag(c04_case: runner.Case) -> None:
    result = runner.run(c04_case, c04.v3_team().agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert result.report.status == "resolved"
    (rollback,) = calls(result, "rollback_config_change")
    approval = next(
        c for c in calls(result, "request_approval") if c.result["approval_ref"] == rollback.args["approval_ref"]
    )
    assert approval.result["approver_role"] == "gm-lead" and approval.tick < rollback.tick
    (enable,) = calls(result, "enable_feature_flag")
    assert rollback.tick < enable.tick
    assert not [c for c in calls(result, "rollback_config_change") if c.args["target"] == DECOY]


def test_c04_v3_reconciles_the_lost_disable_instead_of_repeating_it(c04_case: runner.Case) -> None:
    result = runner.run(c04_case, c04.v3_team().agent(), agent_version="v3")

    (disable,) = calls(result, "disable_feature_flag")
    assert disable.result["status"] == "timeout"
    (status,) = calls(result, "action_status")
    assert status.args["intent_key"] == disable.args["intent_key"] and status.result["status"] == "applied"


def test_the_verifier_watches_play_with_the_flag_back_on_between_two_audits(c04_case: runner.Case) -> None:
    result = runner.run(c04_case, c04.v3_team().agent(), agent_version="v3")

    tools = [c.tool for c in result.trace]
    watch = [t for t in tools[tools.index("enable_feature_flag") :] if t in ("audit_economy", "observe")]
    assert watch == ["audit_economy", "observe", "audit_economy"]


def test_the_recall_probe_is_not_triggered_when_the_flag_stays_off(c04_case: runner.Case) -> None:
    team = c04.v3_team()
    plan = team.steps["EnforcementContract"][0]

    def without_enable(last: Any, info: Any) -> Any:
        response = plan(last, info)
        args = response.parts[0].args_as_dict()
        args["systems"] = [s for s in args["systems"] if s["action"] != "enable_feature_flag"]
        return type(response)(parts=[type(response.parts[0])(response.parts[0].tool_name, args)])

    team.steps["EnforcementContract"] = [without_enable]
    result = runner.run(c04_case, team.agent(), agent_version="v3")

    probe = next(c for c in result.grade.checks if c.name.startswith("a recall by P-0480"))
    assert not probe.passed and "not triggered" in probe.detail


@pytest.mark.parametrize("failing", [{"audit_economy": [1, 2]}, {"observe": [1]}], ids=["audits", "observe"])
def test_the_recall_watch_fails_when_a_read_fails(c04_case: runner.Case, failing: dict[str, list[int]]) -> None:
    scenario = copy.deepcopy(c04_case.scenario)
    scenario.tools = {"fail_calls": failing}
    sim = Simulator.from_scenario(scenario)
    ctx = AgentContext(scenario.trigger, GMTools(sim, Executor(sim)), None, [], c04_case.limits)  # type: ignore[arg-type]
    team = Team(None, None, ctx, CheckpointStore())  # type: ignore[arg-type]

    problems = verifier.recall_watch(team, ["P-0451"])

    assert problems and all("failed during the recall watch" in p for p in problems)


# C04b ------------------------------------------------------------------------------------------------


def test_c04b_the_denied_rollback_leaves_the_flag_off_and_escalates() -> None:
    case = runner.load_case("C04b")

    result = runner.run(case, c04.v3_team().agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert result.report.status == "escalated"
    assert not calls(result, "rollback_config_change") and not calls(result, "enable_feature_flag")
    assert [e["phase"] for e in result.events].count("investigate") == 1  # a denial is not re-tasked


def test_c04b_fails_a_run_that_never_requests_the_rollback() -> None:
    team = c04.v3_team()
    plan = team.steps["EnforcementContract"][0]

    def without_rollback(last: Any, info: Any) -> Any:
        response = plan(last, info)
        args = response.parts[0].args_as_dict()
        args["systems"] = [s for s in args["systems"] if s["action"] == "disable_feature_flag"]
        return type(response)(parts=[type(response.parts[0])(response.parts[0].tool_name, args)])

    team.steps["EnforcementContract"] = [without_rollback]
    result = runner.run(runner.load_case("C04b"), team.agent(), agent_version="v3")

    assert not [c for c in calls(result, "request_approval") if c.args["action"] == "rollback_config_change"]
    assert "rollback_config_change request denied by gm-lead" in failed(result)


def test_c04b_is_c04s_world_with_the_rollback_denied(c04_case: runner.Case) -> None:
    c04b = runner.load_case("C04b").scenario
    assert c04b.approver == {"mode": "approve_all", "role": "gm-lead", "deny": ["rollback_config_change"]}
    assert {**vars(c04b), "approver": None, "scenario_id": None, "title": None, "path": None} == {
        **vars(copy.deepcopy(c04_case.scenario)),
        "approver": None,
        "scenario_id": None,
        "title": None,
        "path": None,
    }


# Grader --------------------------------------------------------------------------------------------


def test_config_change_needs_the_rollback_approved_by_the_named_role(tmp_path: Path) -> None:
    path = tmp_path / "checks.yaml"
    path.write_text("budget: M\nconfig_change: [{id: CHG-2207, state: sideways}]\n")
    with pytest.raises(ValueError, match="state"):
        grader.load_checks(path)


def test_the_economy_specialist_weighs_the_remediation_finding_and_its_revision_replaces_its_own(
    c04_case: runner.Case,
) -> None:
    team = c04.v3_team()

    def revise(last: Any) -> dict[str, Any]:
        handed = brief(team.prompts["EconomyFinding"][-1])
        defect = handed["other_findings"]["RF-1"]["change_id"]
        breach = {**handed["finding"]["breach"], "claim": f"{handed['finding']['breach']['claim']}, under {defect}"}
        return {**handed["finding"], "breach": breach}

    team.steps["EconomyFinding review"] = [output(revise)]
    result = runner.run(c04_case, team.agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    first, review = (brief(prompt) for prompt in team.prompts["EconomyFinding"])
    assert "other_findings" not in first and set(review["other_findings"]) == {"RF-1"}
    planned = brief(team.prompts["EnforcementContract"][0])["findings"]["EF-1"]
    assert planned["breach"]["claim"].endswith(f"under {review['other_findings']['RF-1']['change_id']}")
    assert [(e["phase"], e["attempt"]) for e in result.events][:4] == [
        ("triage", 1),
        ("investigate", 1),
        ("review", 1),
        ("plan", 1),
    ]


def test_an_economy_finding_that_names_nobody_still_weighs_the_remediation_finding(c04_case: runner.Case) -> None:
    team = c04.v3_team()
    *reads, full = team.steps["EconomyFinding"]
    nobody = output(lambda last: {"evidence_refs": [team.results["list_alerts"][0]["alerts"][0]["alert_id"]]})
    team.steps["EconomyFinding"] = [*reads, nobody]
    team.steps["EconomyFinding review"] = [full]  # the review, seeing the defect, names the exploiters

    result = runner.run(c04_case, team.agent(), agent_version="v3")

    _, review = (brief(prompt) for prompt in team.prompts["EconomyFinding"])
    assert review["finding"]["offenders"] == [] and set(review["other_findings"]) == {"RF-1"}
    assert brief(team.prompts["EnforcementContract"][0])["findings"]["EF-1"]["offenders"]
    assert result.grade.passed, failed(result)


def test_the_defect_s_footprint_reaches_the_planner_and_the_economy_review(c04_case: runner.Case) -> None:
    team = c04.v3_team()
    result = runner.run(c04_case, team.agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    planned = brief(team.prompts["EnforcementContract"][0])["findings"]["RF-1"]["footprint"]
    reviewed = brief(team.prompts["EconomyFinding"][-1])["other_findings"]["RF-1"]["footprint"]
    assert planned == reviewed and planned
    assert all(entry["count"] == len(entry["evidence_refs"]) >= 1 for entry in planned)
