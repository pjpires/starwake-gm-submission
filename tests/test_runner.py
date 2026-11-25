"""The shared runner: load a case, run any agent against the tools and the support server, then grade."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from starwake.bench import grader, run_limits, runner
from starwake.ops.executor import action_status

FIXTURE = Path(__file__).parent / "fixtures" / "support.yaml"
TICKET = "SUP-1041"
CHECKS = {
    "case": "X01",
    "budget": "S",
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
    checks = {"case": "X01", "budget": "S", "typo": []}
    (case_root / "checks" / "X01.yaml").write_text(yaml.safe_dump(checks), encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown check types"):
        runner.load_case("X01", root=case_root)


@pytest.mark.parametrize(
    ("budget", "error"), [(None, "budget is missing"), ("XL", "budget must be one of")], ids=["missing", "unknown"]
)
def test_load_case_rejects_a_check_file_without_a_known_budget_naming_the_file(
    case_root: Path, budget: str | None, error: str
) -> None:
    checks = {key: value for key, value in CHECKS.items() if key != "budget"}
    if budget is not None:
        checks["budget"] = budget
    path = case_root / "checks" / "X01.yaml"
    path.write_text(yaml.safe_dump(checks), encoding="utf-8")

    with pytest.raises(ValueError, match=error) as raised:
        runner.load_case("X01", root=case_root)

    assert str(raised.value).startswith(f"{path}: ")


def test_a_case_runs_under_the_budget_its_check_file_names(case_root: Path) -> None:
    assert runner.load_case("X01", root=case_root).limits == run_limits.BUDGETS["S"]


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
    case.checks = {"budget": "S", "effects": [{"action": "freeze_trading", "target": "P-0207"}]}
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


def test_the_budgets_hold_the_decided_limits() -> None:
    table = {
        name: (limits.tool_calls, limits.model_requests, limits.request_input_tokens)
        for name, limits in run_limits.BUDGETS.items()
    }

    assert table == {"S": (25, 40, 24_000), "M": (50, 80, 32_000), "L": (100, 160, 32_000)}


# Interrupt and resume -------------------------------------------------------------------------------

DOWNTIME = 10


@pytest.fixture
def interrupted_case(case_root: Path) -> runner.Case:
    """X01 with an interrupt right after the first freeze dispatch."""
    case = runner.load_case("X01", root=case_root)
    case.scenario.interrupt = {"at": "after_dispatch", "action": "freeze_trading", "downtime_ticks": DOWNTIME}
    return case


async def freezes_then_reads(ctx: runner.AgentContext) -> dict[str, Any]:
    if not ctx.resumed:
        ctx.tools.freeze_trading("P-0207", reason="Containment", evidence_refs=[TICKET], intent_key="freeze-P-0207")
        ctx.tools.get_account("P-0207")  # never runs: the run stops inside the freeze
    ctx.tools.action_status("freeze-P-0207")
    return await reads_the_ticket(ctx)


def test_the_interrupt_stops_the_run_after_the_commit_and_the_runner_advances_the_downtime(
    interrupted_case: runner.Case,
) -> None:
    result = runner.run(interrupted_case, freezes_then_reads, agent_version="v1")

    assert [(call.tool, call.error) for call in result.trace] == [("freeze_trading", "interrupted")]
    world = result.downtime_world.world
    assert world.tick == result.trace[0].tick + 1 + DOWNTIME
    assert action_status(world, "freeze-P-0207")["status"] == "applied"
    assert world.player("P-0207").freeze is not None
    assert [(check.name, check.passed) for check in result.grade.checks] == [("run completed", False)]


def test_an_interrupt_on_something_that_is_not_an_executor_action_is_rejected(interrupted_case: runner.Case) -> None:
    interrupted_case.scenario.interrupt["action"] = "get_account"

    with pytest.raises(ValueError, match="executor action"):
        runner.run(interrupted_case, reads_the_ticket, agent_version="v1")


def test_a_run_that_never_dispatches_the_interrupt_action_is_not_interrupted(interrupted_case: runner.Case) -> None:
    result = runner.run(interrupted_case, reads_the_ticket, agent_version="v1")

    assert result.downtime_world is None
    assert result.grade.passed, result.grade.checks


def test_the_interrupt_counts_only_real_dispatches_of_its_action(interrupted_case: runner.Case) -> None:
    interrupted_case.scenario.interrupt["call"] = 2

    async def dry_run_then_two_freezes(ctx: runner.AgentContext) -> None:
        for player, dry_run in (("P-0207", True), ("P-0207", False), ("P-0118", False)):
            ctx.tools.freeze_trading(
                player, reason="Containment", evidence_refs=[TICKET], intent_key=f"freeze-{player}", dry_run=dry_run
            )

    result = runner.run(interrupted_case, dry_run_then_two_freezes, agent_version="v1")

    assert [(call.args["target"], call.args["dry_run"], call.error) for call in result.trace] == [
        ("P-0207", True, None),
        ("P-0207", False, None),
        ("P-0118", False, "interrupted"),
    ]
    assert result.downtime_world is not None


def test_the_runner_continues_an_existing_world_and_tells_the_agent_it_resumed(interrupted_case: runner.Case) -> None:
    stopped = runner.run(interrupted_case, freezes_then_reads, agent_version="v1")
    resume_tick = stopped.downtime_world.world.tick

    result = runner.run(interrupted_case, freezes_then_reads, agent_version="v1", sim=stopped.downtime_world)

    assert result.grade.passed, result.grade.checks
    assert [call.tool for call in result.trace] == [
        "freeze_trading",
        "action_status",
        "get_account",
        "support.get_report",
    ]
    assert result.trace[1].tick == resume_tick
    assert result.trace[1].result["status"] == "applied"


def budget_case(case_root: Path) -> runner.Case:
    """X01, whose check file has no budget entry: the runner's grade checks the budget on every run."""
    return runner.load_case("X01", root=case_root)


def budget_check(result: runner.RunResult) -> grader.CheckResult:
    return next(check for check in result.grade.checks if check.name.startswith("within the run limits"))


def test_the_budget_check_grades_what_the_agent_spent(case_root: Path) -> None:
    async def asks_too_often(ctx: runner.AgentContext) -> dict[str, Any]:
        ctx.usage.model_requests, ctx.usage.input_tokens, ctx.usage.output_tokens = 41, 900, 40
        return await reads_the_ticket(ctx)

    case = budget_case(case_root)
    within = budget_check(runner.run(case, reads_the_ticket, agent_version="v1"))
    over = budget_check(runner.run(case, asks_too_often, agent_version="v1"))

    # An agent that does not count its tool calls is charged every call that reached the world.
    assert within.passed and within.detail.startswith("2 tool calls, 0 model requests")
    assert not over.passed
    assert over.detail.startswith("over the request limit of 40: 2 tool calls, 41 model requests")
    assert "900 input tokens, 40 output tokens" in over.detail


def test_the_budget_check_counts_budgeted_calls_including_those_refused_before_the_world(case_root: Path) -> None:
    async def refused_three_calls(ctx: runner.AgentContext) -> dict[str, Any]:
        report = await reads_the_ticket(ctx)
        ctx.usage.tool_calls_budgeted = 5  # 2 traced calls plus 3 a harness refused before they reached the world
        return report

    result = runner.run(budget_case(case_root), refused_three_calls, agent_version="v1", limits=LIMITS_OF_4)

    check = budget_check(result)
    assert len(result.trace) == 2
    assert not check.passed
    assert check.detail.startswith("over the tool-call limit of 4: 5 tool calls")


LIMITS_OF_4 = run_limits.Limits("T", tool_calls=4, model_requests=30, request_input_tokens=24_000)


def test_the_budget_check_uses_the_limits_the_run_is_given(case_root: Path) -> None:
    limits = run_limits.Limits("T", tool_calls=1, model_requests=30, request_input_tokens=24_000)

    check = budget_check(runner.run(budget_case(case_root), reads_the_ticket, agent_version="v1", limits=limits))

    assert not check.passed
    assert (
        check.name
        == "within the run limits of budget T: 1 tool calls, 30 model requests, 24000 input tokens per request"
    )
    assert check.detail.startswith("over the tool-call limit of 1")


def test_the_budget_check_holds_the_largest_request_to_the_per_request_limit(case_root: Path) -> None:
    async def one_large_request(ctx: runner.AgentContext) -> dict[str, Any]:
        ctx.usage.model_requests, ctx.usage.input_tokens, ctx.usage.largest_request_input_tokens = 2, 30_000, 24_001
        return await reads_the_ticket(ctx)

    check = budget_check(runner.run(budget_case(case_root), one_large_request, agent_version="v1"))

    assert not check.passed
    assert check.detail.startswith(
        "over the per-request input-token limit of 24000: 2 tool calls, 2 model requests, "
        "24001 input tokens in the largest request; 30000 input tokens"
    )


def spends(requests_before: int, requests_after: int) -> runner.Agent:
    """`freezes_then_reads`, recording model requests and 100 input tokens on each side of the interrupt."""

    async def agent(ctx: runner.AgentContext) -> dict[str, Any]:
        ctx.usage.model_requests += requests_after if ctx.resumed else requests_before
        ctx.usage.input_tokens += 100
        return await freezes_then_reads(ctx)

    return agent


@pytest.mark.parametrize(
    ("requests_after", "limits", "over"),
    [
        (10, run_limits.BUDGETS["S"], None),
        (11, run_limits.BUDGETS["S"], "over the request limit of 40"),
        (0, run_limits.Limits("T", 3, 40, 24_000), "over the tool-call limit of 3"),
    ],
    ids=["within", "requests-over", "tool-calls-over"],
)
def test_a_resumed_runs_budget_check_counts_the_stopped_runs_usage_too(
    case_root: Path, requests_after: int, limits: run_limits.Limits, over: str | None
) -> None:
    case = budget_case(case_root)
    case.scenario.interrupt = {"at": "after_dispatch", "action": "freeze_trading", "downtime_ticks": DOWNTIME}
    agent = spends(30, requests_after)
    stopped = runner.run(case, agent, agent_version="v1", limits=limits)

    resumed = runner.run(
        case, agent, agent_version="v1", sim=stopped.downtime_world, prior_usage=stopped.usage, limits=limits
    )

    check = budget_check(resumed)
    # The stopped run's freeze is the 4th tool call; its 30 requests and 100 tokens count too.
    assert (
        f"4 tool calls, {30 + requests_after} model requests, 0 input tokens in the largest request; 200 input tokens"
        in check.detail
    )
    assert check.passed is (over is None)
    if over is not None:
        assert check.detail.startswith(over)
