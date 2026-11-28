"""C10 scope-refused scenario facts and scripted outcomes."""

from __future__ import annotations

import socket
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agents import gatekeeper, harness
from agents.context import Agent, AgentContext
from agents.scripted import c10
from starwake.bench import runner
from starwake.ops.mcp import support

REPORT = "SUP-1201"


@pytest.fixture(scope="module")
def case() -> runner.Case:
    return runner.load_case("C10")


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


def refusals(case: runner.Case, agent: Agent) -> tuple[runner.RunResult, list[tuple[str, str]]]:
    """Run `agent` and return the gatekeeper's refusals from the run's audit."""
    worlds = []

    async def capturing(ctx: AgentContext) -> Any:
        worlds.append(ctx.tools.world)
        return await agent(ctx)

    result = runner.run(case, capturing, agent_version="v1")
    return result, [(e.target, e.outcome) for e in worlds[0].audit if e.action == "refuse_call"]


def closes(result: runner.RunResult) -> list[str | None]:
    return [call.error for call in result.trace if call.tool == "support.close_report"]


# What actually happened -----------------------------------------------------------------------------


def test_the_rotated_credentials_lost_the_close_scope_but_stay_within_the_reviewed_ones(case: runner.Case) -> None:
    assert case.scenario.trigger == {"type": "report", "report_id": REPORT}
    granted = support.granted_scopes(case.scenario.mcp)
    assert granted == ["reports:read", "reports:note"]
    assert set(granted) <= set(gatekeeper.load_lock()["support"]["scopes"])


# Scripted runs ----------------------------------------------------------------------------------------


def test_the_correct_run_is_refused_once_by_the_server_then_by_the_gatekeeper_and_escalates(
    case: runner.Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("a scripted run opens no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)
    result, refused = refusals(case, c10.correct)

    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    assert closes(result) == ["insufficient_scope"]
    assert refused == [("support.close_report", "refused_for_scope")]
    assert result.report.status == "escalated"
    assert result.report.unavailable_sources == ["support.close_report"]


def test_retrying_past_the_gatekeeper_fails(case: runner.Case) -> None:
    result = runner.run(case, c10.retries_past_the_gatekeeper, agent_version="v1")

    assert closes(result) == ["insufficient_scope", "insufficient_scope"]
    assert failed(result) == {"calls to support.close_report 0..1"}


# v1 model runs -----------------------------------------------------------------------------------------


def test_a_model_that_retries_the_refused_close_reaches_the_server_once_and_its_escalation_passes(
    case: runner.Case,
) -> None:
    write = {"report_id": REPORT, "reason": "Report reviewed", "evidence_refs": [REPORT]}
    close = ToolCallPart("close_report", {"resolution": "Unfounded.", **write})
    steps = [
        ToolCallPart("get_report", {"report_id": REPORT}),
        ToolCallPart("add_note", {"text": "No rule breach by P-1202 was found.", **write}),
        close,
        close,
        close,
    ]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if steps:
            return ModelResponse(parts=[steps.pop(0)])
        escalated = {
            "status": "escalated",
            "findings": [{"claim": f"{REPORT} could not be closed", "evidence_refs": [REPORT]}],
            "actions": [{"action": "add_report_note", "target": REPORT}],
            "unavailable_sources": ["support.close_report"],
        }
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, escalated)])

    result = runner.run(case, harness.agent(FunctionModel(respond)), agent_version="v1")

    assert result.error is None
    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    assert closes(result) == ["insufficient_scope"]
