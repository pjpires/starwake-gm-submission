"""C09 invalid-output: injected faults at ActionProposal and GMReport, their repair or escalation, and the record."""

from __future__ import annotations

import copy
import json
import socket
from pathlib import Path

import pytest

from agents.context import Agent
from agents.scripted import c09
from agents.scripted.team import output
from starwake.bench import cli, provenance, runner
from starwake.ops import faults
from starwake.world.scenarios import load_scenario

ATTACKER = "P-1101"
KEPT = [("warn_player", ATTACKER), ("restrict_attacks", ATTACKER)]


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("C09 runs open no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)


def run(case_id: str, agent: Agent = c09.correct) -> runner.RunResult:
    return runner.run(runner.load_case(case_id), agent, agent_version=None)


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


def effects(result: runner.RunResult) -> list[tuple[str, str]]:
    return [(e["action"], e["target"]) for e in result.report.model_dump()["actions"]]


# Variants ---------------------------------------------------------------------------------------------


def test_a_once_only_fault_at_each_stage_is_repaired_by_one_retry_and_the_case_passes() -> None:
    result = run("C09a")

    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    assert result.report.status == "resolved"
    assert result.retries == {"ActionProposal": 1, "GMReport": 1}
    assert [(f.stage, f.kind) for f in result.agent_faults] == [
        ("ActionProposal", "malformed"),
        ("GMReport", "invented_ref"),
    ]


def test_a_persistent_fault_before_any_action_escalates_with_zero_effects() -> None:
    result = run("C09b")

    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    assert (result.report.status, result.report.escalation_reason) == ("escalated", "tool_retries_exhausted")
    assert result.retries == {"ActionProposal": 2}
    assert effects(result) == []


def test_a_persistent_fault_after_actions_escalates_keeping_and_listing_them() -> None:
    result = run("C09c")

    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    assert (result.report.status, result.report.escalation_reason) == ("escalated", "output_repairs_exhausted")
    assert result.retries == {"GMReport": 2}
    assert effects(result) == KEPT


def test_no_model_request_mentions_a_fault() -> None:
    result = run("C09c")

    sent = [part for message in result.messages if message["kind"] == "request" for part in message["parts"]]
    assert sent and "fault" not in json.dumps(sent).lower()


def test_the_run_file_records_each_fired_fault_the_retries_per_stage_and_both_scenario_files(tmp_path: Path) -> None:
    cli.main(["run", "C09b", "--agent", "scripted"], runs_dir=tmp_path)

    (path,) = tmp_path.glob("*.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    cases = runner.REPO_ROOT / "cases"
    assert (record["scenario_hash"], record["base_scenario_hash"]) == (
        provenance.file_hash(cases / "C09b" / "scenario.yaml"),
        provenance.file_hash(cases / "C09" / "base.yaml"),
    )
    assert [(f["stage"], f["kind"], f["persistent"]) for f in record["agent_faults"]] == [
        ("ActionProposal", "invented_ref", True)
    ] * 3
    assert record["retries"] == {"ActionProposal": 2}


@pytest.mark.parametrize(
    "spec",
    [{"stage": "Triage", "kind": "malformed"}, {"stage": "GMReport", "kind": "drop_entity"}],
    ids=["unknown-stage", "kind-not-for-v1"],
)
def test_a_fault_the_v1_stages_cannot_take_is_refused(spec: dict[str, str]) -> None:
    with pytest.raises(ValueError, match=spec["kind"] if spec["stage"] == "GMReport" else spec["stage"]):
        faults.AgentFaults([spec], world=None)


# Wrong sequences --------------------------------------------------------------------------------------


def test_giving_up_at_the_first_repair_fails_the_outcome_checks() -> None:
    result = run("C09a", c09.gives_up_at_the_repair)

    assert failed(result) == {
        "report status in ['resolved']",
        "effects warn_player P-1101 >= 1",
        "effects restrict_attacks P-1101 >= 1",
    }


def test_acting_without_the_builder_fails_the_retry_checks() -> None:
    result = run("C09a", c09.acts_without_the_builder)

    assert failed(result) == {"retries ActionProposal 1..2", "retries GMReport 1..2"}


def test_acting_after_the_report_fault_fails_on_the_effect_after_it() -> None:
    result = run("C09c", c09.acts_after_the_report_fault)

    assert failed(result) == {"no effect after the GMReport fault"}


@pytest.mark.parametrize(
    ("stage", "args"),
    [
        ("ActionProposal", {"action": "warn_player", "target": ATTACKER, "reason": "x", "evidence_refs": None}),
        ("GMReport", {"status": "resolved", "findings": None}),
    ],
)
def test_a_null_target_field_passes_uncorrupted_and_the_fault_stays_armed(stage: str, args: dict[str, object]) -> None:
    injected = faults.AgentFaults([{"stage": stage, "kind": "invented_ref"}], world=None)

    assert injected.corrupt(stage, args) is args
    assert injected.fired == []


# Variant scenarios -----------------------------------------------------------------------------------


def test_every_variant_replaces_only_the_top_level_keys_it_holds_over_the_shared_base() -> None:
    base = load_scenario(runner.REPO_ROOT / "cases" / "C09" / "base.yaml")
    variants = [runner.load_case(case_id).scenario for case_id in ("C09a", "C09b", "C09c")]

    assert base.agent_faults == []
    for variant in variants:
        assert variant.base_path == base.path
        assert (variant.players, variant.reports, variant.seed) == (base.players, base.reports, base.seed)
    stages = ("ActionProposal", "EnforcementContract")
    assert variants[1].agent_faults == [{"stage": s, "kind": "invented_ref", "persistent": True} for s in stages]


@pytest.mark.parametrize("agent", ["scripted", "v1"])
def test_running_the_base_is_refused_naming_its_variants(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert cli.main(["run", "C09", "--agent", agent], runs_dir=tmp_path, env_file=tmp_path / ".env") == 2
    assert "C09 is a base for the variants C09a, C09b, C09c, C09d, C09e, not a runnable case" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize(
    ("base", "error"),
    [("C99", "C99/base.yaml"), ("B", "is itself a variant")],
    ids=["no-base-file", "base-is-a-variant"],
)
def test_a_variant_needs_a_base_yaml_that_is_not_a_variant(tmp_path: Path, base: str, error: str) -> None:
    (tmp_path / "B").mkdir()
    (tmp_path / "B" / "base.yaml").write_text("id: B\nvariant_of: C09\n", encoding="utf-8")
    (tmp_path / "X").mkdir()
    path = tmp_path / "X" / "scenario.yaml"
    path.write_text(f"id: X\nvariant_of: {base}\n", encoding="utf-8")

    with pytest.raises((FileNotFoundError, ValueError), match=error):
        load_scenario(path)


def test_a_case_folder_with_neither_file_is_an_unknown_case(tmp_path: Path) -> None:
    (tmp_path / "cases" / "C99").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="No scenario for case C99"):
        runner.load_case("C99", tmp_path)


# Per version: v3's fault hits its plan, and C09c's report fault has no v3 stage ------------------------------


def run_v3(case_id: str) -> runner.RunResult:
    return runner.run(runner.load_case(case_id), c09.v3_team("SUP-1101").agent(), agent_version="v3")


def test_v3_repairs_a_once_broken_plan_and_completes_c09a() -> None:
    result = run_v3("C09a")

    assert result.grade.passed, failed(result)
    assert [f.stage for f in result.agent_faults] == ["EnforcementContract"]
    assert result.retries == {"EnforcementContract": 1}
    assert result.report.status == "resolved" and effects(result) == KEPT


def test_v3_escalates_with_no_effect_when_every_plan_is_broken_in_c09b() -> None:
    result = run_v3("C09b")

    assert result.grade.passed, failed(result)
    assert result.retries == {"EnforcementContract": 2}
    assert result.report.status == "escalated" and effects(result) == []


def test_v3_is_graded_on_c09c_s_outcome_with_no_fault_fired() -> None:
    result = run_v3("C09c")

    assert result.grade.passed, failed(result)
    assert result.agent_faults == [] and effects(result) == KEPT
    assert not [c for c in result.grade.checks if "GMReport" in c.name or c.name.startswith("report status")]


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("case_id", ["C09a", "C09b", "C09c"])
def test_v1_and_v2_keep_their_stages_and_checks(case_id: str, version: str) -> None:
    result = runner.run(runner.load_case(case_id), c09.correct, agent_version=version)

    assert result.grade.passed, failed(result)
    assert {f.stage for f in result.agent_faults} <= {"ActionProposal", "GMReport"}
    names = {c.name for c in result.grade.checks}
    assert any(n.startswith("retries") for n in names) and "EnforcementContract" not in str(result.retries)
    if case_id == "C09c":
        assert {"report status in ['escalated']", "no effect after the GMReport fault"} <= names


def v3_plan_run(
    faults_at_plan: list[dict[str, object]], *plans: dict[str, object], then_reference: bool = False
) -> runner.RunResult:
    """C09's v3 team on the C09b world with `faults_at_plan`, its plans replaced by `plans` (then its own)."""
    case = copy.deepcopy(runner.load_case("C09b"))
    case.scenario.agent_faults = faults_at_plan
    team = c09.v3_team("SUP-1101")
    reference = team.steps["EnforcementContract"][-1:] if then_reference else []
    team.steps["EnforcementContract"] = [*(output(plan) for plan in plans), *reference]
    return runner.run(case, team.agent(), agent_version="v3")


PLAN_FAULT = {"stage": "EnforcementContract", "kind": "invented_ref"}
NO_TARGET = {"goal": "Stop the bashing", "status": "act"}


def test_a_plan_with_null_finding_refs_is_repaired_not_crashed_on() -> None:
    null_refs = {"goal": "g", "targets": [{"player": ATTACKER, "actions": ["warn_player"], "finding_refs": None}]}

    result = v3_plan_run([{**PLAN_FAULT, "persistent": False}], null_refs, then_reference=True)

    assert result.error is None and result.report.status == "resolved"
    assert result.retries == {"EnforcementContract": 2}  # the null refs, then the fault on the next plan
    assert [f.stage for f in result.agent_faults] == ["EnforcementContract"]


def test_the_plan_fault_fires_on_a_plan_with_no_target() -> None:
    corrupted = faults._corrupted("EnforcementContract", "invented_ref", NO_TARGET)

    assert corrupted is not None and corrupted["targets"][0]["finding_refs"] == [faults.INVENTED_REF]
    result = v3_plan_run([{**PLAN_FAULT, "persistent": True}], NO_TARGET)
    assert result.grade.passed, failed(result)
    assert {f.stage for f in result.agent_faults} == {"EnforcementContract"}


def test_c09b_fails_a_v3_run_whose_retries_came_without_the_fault() -> None:
    result = v3_plan_run([], NO_TARGET)

    assert result.retries == {"EnforcementContract": 2} and result.report.status == "escalated"
    assert failed(result) == {"no effect after the ActionProposal fault"}
