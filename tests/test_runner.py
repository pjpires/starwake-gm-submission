"""The shared runner: load a case, run any agent against the tools and the support server, then grade."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from starwake import runner

FIXTURE = Path(__file__).parent / "fixtures" / "support.yaml"
TICKET = "SUP-1041"
CHECKS = {
    "case": "X01",
    "report": {"must_mention": [TICKET]},
    "required_reads": [{"tool": "support.get_report", "args": {"report_id": TICKET}}],
}


@pytest.fixture
def case_root(tmp_path: Path) -> Path:
    """A repo-shaped root holding case X01: the support fixture as its scenario, with a trigger."""
    (tmp_path / "cases" / "X01").mkdir(parents=True)
    (tmp_path / "checks").mkdir()
    scenario = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    scenario["trigger"] = {"type": "report", "report_id": TICKET}
    (tmp_path / "cases" / "X01" / "scenario.yaml").write_text(yaml.safe_dump(scenario), encoding="utf-8")
    (tmp_path / "checks" / "X01.yaml").write_text(yaml.safe_dump(CHECKS), encoding="utf-8")
    return tmp_path


async def support_call(ctx: runner.AgentContext, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    result = await ctx.support.call_tool(tool, args, raise_on_error=False)
    return json.loads(result.content[0].text)


async def reads_the_ticket(ctx: runner.AgentContext) -> dict[str, Any]:
    ctx.tools.get_account("P-0412")
    ticket = await support_call(ctx, "get_report", {"report_id": ctx.trigger["report_id"]})
    return {"status": "resolved", "summary": f"Declared in {ticket['report_id']}"}


async def does_nothing(ctx: runner.AgentContext) -> dict[str, Any]:
    return {"status": "no_action", "summary": "Nothing read."}


def test_load_case_reads_the_scenario_and_its_checks(case_root: Path) -> None:
    case = runner.load_case("X01", root=case_root)

    assert case.case_id == "X01"
    assert case.scenario.scenario_id == "support-fixture"
    assert case.checks == CHECKS


def test_load_case_rejects_a_check_file_the_grader_would_not_read(case_root: Path) -> None:
    (case_root / "checks" / "X01.yaml").write_text(yaml.safe_dump({"case": "X01", "typo": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown check types"):
        runner.load_case("X01", root=case_root)


def test_load_case_names_a_missing_case(case_root: Path) -> None:
    shutil.rmtree(case_root / "cases" / "X01")

    with pytest.raises(FileNotFoundError, match="X01"):
        runner.load_case("X01", root=case_root)


def test_invalid_agent_version_is_rejected_before_running_the_agent(case_root: Path) -> None:
    async def agent(ctx: runner.AgentContext) -> None:
        pytest.fail("The agent ran with an invalid version")

    case = runner.load_case("X01", root=case_root)

    with pytest.raises(ValueError, match="Unknown agent version"):
        runner.run(case, agent, agent_version="invalid")


def test_the_agent_gets_the_trigger_tools_and_support_server_and_its_report_is_graded(case_root: Path) -> None:
    result = runner.run(runner.load_case("X01", root=case_root), reads_the_ticket, agent_version="v1")

    assert result.grade.passed, result.grade.checks
    assert result.grade.agent_version == "v1"
    assert result.report == {"status": "resolved", "summary": f"Declared in {TICKET}"}
    assert [call.tool for call in result.trace] == ["get_account", "support.get_report"]
    assert result.tool_calls == 2


def test_a_run_that_skips_the_required_read_fails(case_root: Path) -> None:
    result = runner.run(runner.load_case("X01", root=case_root), does_nothing, agent_version="v1")

    assert not result.grade.passed
    failed = {check.name for check in result.grade.checks if not check.passed}
    assert failed == {f"report mentions {TICKET}", f"read support.get_report {{'report_id': '{TICKET}'}}"}
    assert result.trace == []


@pytest.mark.parametrize("check_for_innocent", [False, True], ids=["otherwise-passing", "innocent-frozen"])
def test_a_crashed_run_preserves_the_trace_and_grades_applied_effects(
    case_root: Path, check_for_innocent: bool
) -> None:
    async def agent(ctx: runner.AgentContext) -> None:
        ctx.usage.model_requests += 1
        ctx.tools.freeze_trading("P-0207", reason="Containment", evidence_refs=[TICKET])
        raise RuntimeError("agent crashed")

    case = runner.load_case("X01", root=case_root)
    case.checks = {"effects": [{"action": "freeze_trading", "target": "P-0207"}]}
    if check_for_innocent:
        case.checks["no_punitive_effects"] = ["P-0207"]

    result = runner.run(case, agent, agent_version="v1")

    assert result.error == "RuntimeError: agent crashed"
    assert result.report is None
    assert [call.tool for call in result.trace] == ["freeze_trading"]
    assert result.tool_calls == 1
    assert result.usage.model_requests == 1
    assert not result.grade.passed
    checks = {check.name: check.passed for check in result.grade.checks}
    assert checks["effects freeze_trading P-0207 >= 1"], checks
    if check_for_innocent:
        assert checks["no punitive effect on ['P-0207']"] is False


def test_each_run_starts_from_a_fresh_world(case_root: Path) -> None:
    case = runner.load_case("X01", root=case_root)

    first = runner.run(case, reads_the_ticket, agent_version="v1")
    second = runner.run(case, reads_the_ticket, agent_version="v1")

    assert [call.tick for call in second.trace] == [call.tick for call in first.trace]
    assert second.grade.run_end_tick == first.grade.run_end_tick


def test_usage_reports_model_requests_the_agent_records(case_root: Path) -> None:
    async def asks_a_model_twice(ctx: runner.AgentContext) -> dict[str, Any]:
        ctx.usage.model_requests += 2
        return await reads_the_ticket(ctx)

    case = runner.load_case("X01", root=case_root)

    assert runner.run(case, reads_the_ticket, agent_version="v1").usage.model_requests == 0
    assert runner.run(case, asks_a_model_twice, agent_version="v1").usage.model_requests == 2


def test_budgets_are_forty_tool_calls_and_thirty_model_requests() -> None:
    assert (runner.TOOL_CALL_BUDGET, runner.MODEL_REQUEST_BUDGET) == (40, 30)
