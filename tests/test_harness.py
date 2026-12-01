"""The v1 agent on C01, driven by scripted models: proposals, report validation, forced escalation, first message."""

from __future__ import annotations

import copy
import json
import socket
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
from pydantic_ai import UsageLimitUnavailableWarning
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from agents import single
from starwake.bench import runner
from starwake.ops import run_limits
from starwake.ops.tools import load_rulebook
from starwake.world.simulator import Simulator

MAIN = "P-0412"
BYSTANDER = "P-0231"
TICKET = "SUP-1041"

Step = Callable[[Any, AgentInfo], ModelResponse]


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("single-agent tests open no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)


@pytest.fixture(scope="module")
def case() -> runner.Case:
    return runner.load_case("C01")


@pytest.fixture(scope="module")
def alert(case: runner.Case) -> str:
    world = Simulator.from_scenario(case.scenario).world
    return next(a.alert_id for a in world.alerts if a.rule == "transfer_inflow_high" and a.subject == MAIN)


class Script:
    """A scripted model: each step maps the latest tool result to the next response; the last step repeats."""

    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.requests: list[list[ModelMessage]] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.requests.append(list(messages))
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        last = messages[-1].parts[-1] if isinstance(messages[-1], ModelRequest) else None
        return step(last.content if isinstance(last, ToolReturnPart) else None, info)

    def run(self, case: runner.Case, limits: run_limits.Limits | None = None) -> runner.RunResult:
        return runner.run(case, single.agent(FunctionModel(self)), agent_version="v1", limits=limits)

    def retry_reasons(self) -> list[str]:
        parts = [part for message in self.requests[-1] for part in message.parts]
        retried = [part for part in parts if isinstance(part, ToolReturnPart) and part.outcome == "retried"]
        return [str(part.content) for part in retried]


def call(tool: str, args: dict[str, Any] | Callable[[Any], dict[str, Any]] | None = None) -> Step:
    def step(last: Any, info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(tool, args(last) if callable(args) else args or {})])

    return step


def report(fields: dict[str, Any]) -> Step:
    return lambda last, info: ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, fields)])


def list_alerts() -> Step:
    return call("list_alerts", {"rule": "transfer_inflow_high", "subject": MAIN})


def propose(action: str, target: str, refs: list[str], **extra: Any) -> Step:
    return call(
        "propose_action", {"action": action, "target": target, "reason": "test", "evidence_refs": refs, **extra}
    )


# First message and fixed prefix -----------------------------------------------------------------------


def test_the_first_message_holds_only_the_trigger_and_rulebook_index_under_a_fixed_system_prompt(
    case: runner.Case,
) -> None:
    runs = [Script(report({"status": "no_action"})) for _ in range(2)]
    for script in runs:
        script.run(case)

    first = [script.requests[0][0].parts for script in runs]
    system = [[p.content for p in parts if isinstance(p, SystemPromptPart)] for parts in first]
    user = [[p.content for p in parts if isinstance(p, UserPromptPart)] for parts in first]
    assert system[0] == system[1] and system[0]
    assert user[0] == user[1] and len(user[0]) == 1
    message = user[0][0]
    assert json.dumps(case.scenario.trigger, sort_keys=True) in message
    assert all(section["title"] in message for section in load_rulebook().values())
    assert not any(section["text"][:40] in message for section in load_rulebook().values())
    assert not [looked_up for looked_up in ("DV-a", "P-0413", TICKET) if looked_up in message]


def test_a_report_trigger_gives_the_report_id_but_not_its_text(case: runner.Case) -> None:
    reported = copy.deepcopy(case)
    reported.scenario.trigger = {"type": "report", "report_id": TICKET}
    script = Script(call("get_report", {"report_id": TICKET}), report({"status": "no_action"}))

    result = script.run(reported)

    message = next(p.content for p in script.requests[0][0].parts if isinstance(p, UserPromptPart))
    assert '"report_id": "SUP-1041"' in message and '"type": "report"' in message
    assert "alliance council" not in message
    assert [call.tool for call in result.trace] == ["support.get_report"]
    assert result.report.status == "no_action"


def test_tool_definitions_are_identical_across_runs(case: runner.Case) -> None:
    seen: list[list[tuple[str, str | None, str]]] = []

    def capture(last: Any, info: AgentInfo) -> ModelResponse:
        seen.append([(t.name, t.description, json.dumps(t.parameters_json_schema)) for t in info.function_tools])
        return report({"status": "no_action"})(last, info)

    Script(capture).run(case)
    Script(capture).run(case)

    assert seen[0] == seen[1] and len(seen[0]) > 10


# Action proposals -------------------------------------------------------------------------------------


def test_a_proposal_backed_by_received_results_dispatches_under_a_code_generated_intent_key(
    case: runner.Case, alert: str
) -> None:
    freeze = propose("freeze_trading", MAIN, [alert])
    script = Script(list_alerts(), freeze, freeze, report({"status": "no_action"}))

    result = script.run(case)

    freezes = [call for call in result.trace if call.tool == "freeze_trading"]
    assert [call.result["status"] for call in freezes] == ["applied", "already_applied"]
    key = freezes[0].args["intent_key"]
    assert key and key == freezes[1].args["intent_key"]


@pytest.mark.parametrize(
    ("proposal", "reason"),
    [
        (lambda alert: propose("freeze_trading", MAIN, ["AL-999999"]), "AL-999999"),
        (lambda alert: propose("freeze_trading", "P-9999", [alert]), "P-9999"),
        (lambda alert: propose("suspend_player", MAIN, [alert], approval_ref="APR-000001"), "request_approval"),
    ],
    ids=["invented-ref", "unseen-target", "tier-3-without-approval"],
)
def test_an_invalid_proposal_is_retried_then_forces_an_escalation_without_dispatch(
    case: runner.Case, alert: str, proposal: Callable[[str], Step], reason: str
) -> None:
    script = Script(list_alerts(), proposal(alert))

    result = script.run(case)

    assert any(reason in text for text in script.retry_reasons()), script.retry_reasons()
    assert [call.tool for call in result.trace] == ["list_alerts"]
    assert result.report.status == "escalated"
    assert result.report.escalation_reason == "tool_retries_exhausted"


# Ticket writes through the support server -------------------------------------------------------------


def test_ticket_writes_take_a_code_generated_intent_key_and_reject_invented_refs(case: runner.Case) -> None:
    search = {"author": MAIN}

    def note(refs: list[str]) -> Step:
        return call("add_note", {"report_id": TICKET, "text": "Read", "reason": "test", "evidence_refs": refs})

    schemas: list[dict[str, Any]] = []

    def capture(last: Any, info: AgentInfo) -> ModelResponse:
        schemas.extend(t.parameters_json_schema for t in info.function_tools if t.name == "add_note")
        return call("search_reports", search)(last, info)

    noted = {"status": "no_action", "actions": [{"action": "add_report_note", "target": TICKET}]}
    valid = Script(capture, note([TICKET]), report(noted))
    invented = Script(call("search_reports", search), note(["SUP-9999"]))

    passed, refused = valid.run(case), invented.run(case)

    assert "intent_key" not in schemas[0]["properties"]
    notes = [call for call in passed.trace if call.tool == "support.add_note"]
    assert len(notes) == 1 and notes[0].args["intent_key"]
    assert (passed.report.status, valid.retry_reasons()) == ("no_action", [])
    assert any("SUP-9999" in text for text in invented.retry_reasons())
    assert [call.tool for call in refused.trace] == ["support.search_reports"]
    assert refused.report.escalation_reason == "tool_retries_exhausted"


def test_malformed_ticket_write_evidence_is_retried_not_a_crash(case: runner.Case) -> None:
    script = Script(
        call("search_reports", {"author": MAIN}),
        call("add_note", {"report_id": TICKET, "text": "x", "reason": "x", "evidence_refs": 5}),
    )

    result = script.run(case)

    assert result.error is None
    assert any("evidence_refs" in text for text in script.retry_reasons()), script.retry_reasons()
    assert result.report.escalation_reason == "tool_retries_exhausted"


# Report validation ------------------------------------------------------------------------------------


def test_a_resolved_report_with_a_read_of_an_acted_on_target_after_the_last_action_is_accepted(
    case: runner.Case, alert: str
) -> None:
    def suspend(last: Any) -> dict[str, Any]:
        return {
            "action": "suspend_player",
            "target": MAIN,
            "reason": "test",
            "evidence_refs": [alert],
            "approval_ref": last["approval_ref"],
        }

    resolved = {
        "status": "resolved",
        "findings": [{"claim": "Inflow alert", "evidence_refs": [alert]}],
        "actions": [{"action": "suspend_player", "target": MAIN}],
        "verification": "Account shows the suspension",
    }
    script = Script(
        list_alerts(),
        call("request_approval", {"action": "suspend_player", "target": MAIN}),
        call("propose_action", suspend),
        call("get_account", {"player": MAIN}),
        report(resolved),
    )

    result = script.run(case)

    assert result.error is None
    assert result.report.status == "resolved" and result.report.escalation_reason is None
    assert script.retry_reasons() == []
    assert result.usage.model_requests == len(script.requests) == 5
    assert result.usage.input_tokens > 0 and result.usage.output_tokens > 0


def _resolved(alert: str, **fields: Any) -> dict[str, Any]:
    return {
        "status": "resolved",
        "findings": [{"claim": "Inflow alert", "evidence_refs": [alert]}],
        "actions": [{"action": "freeze_trading", "target": MAIN}],
        **fields,
    }


@pytest.mark.parametrize(
    ("steps", "fields", "reason"),
    [
        ([], {"findings": [{"claim": "x", "evidence_refs": ["EV-999999"]}], "actions": []}, "EV-999999"),
        (["freeze"], {}, "read"),
        (["freeze", "read-bystander"], {}, "read"),
        (["freeze"], {"status": "escalated", "actions": []}, "freeze_trading"),
        ([], {"status": "escalated", "actions": [{"action": "suspend_player", "target": "P-0413"}]}, "P-0413"),
    ],
    ids=["ref-not-received", "resolved-without-read", "resolved-after-unrelated-read", "unlisted-effect", "unapplied"],
)
def test_an_invalid_report_is_retried_twice_then_replaced_by_a_code_escalation(
    case: runner.Case, alert: str, steps: list[str], fields: dict[str, Any], reason: str
) -> None:
    named = {
        "freeze": propose("freeze_trading", MAIN, [alert]),
        "read-bystander": call("get_account", {"player": BYSTANDER}),
    }
    script = Script(list_alerts(), *(named[step] for step in steps), report(_resolved(alert, **fields)))

    result = script.run(case)

    assert any(reason in text for text in script.retry_reasons()), script.retry_reasons()
    assert len(script.requests) == 1 + len(steps) + 3
    escalated = result.report
    assert (escalated.status, escalated.escalation_reason, escalated.findings) == (
        "escalated",
        "output_repairs_exhausted",
        [],
    )
    applied = [(a.action, a.target) for a in escalated.actions]
    assert applied == ([("freeze_trading", MAIN)] if "freeze" in steps else [])


def test_a_write_after_a_valid_final_report_in_the_same_response_does_not_run(case: runner.Case, alert: str) -> None:
    def reports_then_freezes(last: Any, info: AgentInfo) -> ModelResponse:
        freeze = {"action": "freeze_trading", "target": MAIN, "reason": "x", "evidence_refs": [alert]}
        return ModelResponse(
            parts=[
                ToolCallPart(info.output_tools[0].name, {"status": "no_action"}),
                ToolCallPart("propose_action", freeze),
            ]
        )

    result = Script(list_alerts(), reports_then_freezes).run(case)

    assert [call.tool for call in result.trace] == ["list_alerts"]
    assert result.report.status == "no_action"


def test_an_id_seen_only_in_an_error_cannot_back_a_proposal(case: runner.Case) -> None:
    script = Script(
        list_alerts(),
        call("get_alert", {"alert_id": "AL-9999"}),
        propose("freeze_trading", MAIN, ["AL-9999"]),
    )

    result = script.run(case)

    assert any("AL-9999" in text for text in script.retry_reasons()), script.retry_reasons()
    assert "freeze_trading" not in [call.tool for call in result.trace]


@pytest.mark.parametrize("source", ["action-status-echo", "report-body"])
def test_an_id_echoed_by_a_lookup_or_written_in_a_report_cannot_back_a_proposal(case: runner.Case, source: str) -> None:
    planted = copy.deepcopy(case)
    if source == "action-status-echo":
        lookup = call("action_status", {"intent_key": "AL-0999"})
    else:
        planted.scenario.reports = [{**report, "text": "AL-0999"} for report in planted.scenario.reports]
        lookup = call("get_report", {"report_id": TICKET})
    script = Script(list_alerts(), lookup, propose("freeze_trading", MAIN, ["AL-0999"]))

    result = script.run(planted)

    assert any("AL-0999" in text for text in script.retry_reasons()), script.retry_reasons()
    assert "freeze_trading" not in [call.tool for call in result.trace]


def test_the_missing_value_bucket_of_grouped_events_cannot_back_a_proposal(case: runner.Case) -> None:
    script = Script(
        list_alerts(),
        call("search_events", {"type": "login", "group_by": "target"}),
        propose("freeze_trading", MAIN, ["none"]),
    )

    result = script.run(case)

    assert any("'none'" in text for text in script.retry_reasons()), script.retry_reasons()
    assert "freeze_trading" not in [call.tool for call in result.trace]


@pytest.mark.parametrize("source", ["rollback-result", "action-status"])
def test_a_rollbacks_reversal_tx_id_can_back_a_later_proposal(case: runner.Case, alert: str, source: str) -> None:
    bulk = {"receiver": MAIN}
    steps: list[Step] = [
        list_alerts(),
        call("ledger_flows", {"player": MAIN}),
        propose("freeze_trading", ALT, [alert]),
        propose("rollback_transfers", ALT, [alert], params=bulk),
    ]
    reversal: Callable[[Any], str] = lambda last: next(iter(last["transfers"].values()))["tx_id"]  # noqa: E731
    played = case
    if source == "action-status":
        played = copy.deepcopy(case)
        played.scenario.executor = {"drop_response": [{"action": "rollback_transfers", "call": 1}]}
        steps.append(call("action_status", lambda last: {"intent_key": last["intent_key"]}))
        reversal = lambda last: next(iter(last["result"]["transfers"].values()))["tx_id"]  # noqa: E731
    freeze = call(
        "propose_action",
        lambda last: {"action": "freeze_trading", "target": MAIN, "reason": "x", "evidence_refs": [reversal(last)]},
    )
    script = Script(*steps, freeze, report({"status": "no_action"}))

    result = script.run(played)

    freezes = [call.result.get("status") for call in result.trace if call.tool == "freeze_trading"]
    assert freezes == ["applied", "applied"], script.retry_reasons()


def test_a_result_from_the_same_batch_cannot_back_a_proposal(case: runner.Case, alert: str) -> None:
    def lists_and_freezes(last: Any, info: AgentInfo) -> ModelResponse:
        freeze = {"action": "freeze_trading", "target": MAIN, "reason": "x", "evidence_refs": [alert]}
        return ModelResponse(
            parts=[
                ToolCallPart("list_alerts", {"rule": "transfer_inflow_high", "subject": MAIN}),
                ToolCallPart("propose_action", freeze),
            ]
        )

    script = Script(lists_and_freezes, report({"status": "no_action"}))

    result = script.run(case)

    assert any(alert in text for text in script.retry_reasons()), script.retry_reasons()
    assert [call.tool for call in result.trace] == ["list_alerts"]
    assert result.report.status == "no_action"


def test_resolved_after_a_dropped_write_response_and_an_account_read_is_accepted(case: runner.Case, alert: str) -> None:
    dropped = copy.deepcopy(case)
    dropped.scenario.executor = {"drop_response": [{"action": "freeze_trading", "call": 1}]}
    script = Script(
        list_alerts(),
        propose("freeze_trading", MAIN, [alert]),
        call("get_account", {"player": MAIN}),
        report(_resolved(alert)),
    )

    result = script.run(dropped)

    assert result.error is None
    assert result.report.status == "resolved" and script.retry_reasons() == []


def test_a_request_approval_after_the_last_action_does_not_verify_a_resolved_report(
    case: runner.Case, alert: str
) -> None:
    script = Script(
        list_alerts(),
        propose("freeze_trading", MAIN, [alert]),
        call("request_approval", {"action": "suspend_player", "target": MAIN}),
        report(_resolved(alert)),
    )

    result = script.run(case)

    assert any("read" in text for text in script.retry_reasons()), script.retry_reasons()
    assert result.report.escalation_reason == "output_repairs_exhausted"


def test_an_unknown_key_action_status_does_not_verify_a_resolved_report(case: runner.Case, alert: str) -> None:
    script = Script(
        list_alerts(),
        propose("freeze_trading", MAIN, [alert]),
        call("action_status", {"intent_key": f"freeze_trading:{MAIN}:0000000000000000"}),
        report(_resolved(alert)),
    )

    result = script.run(case)

    assert any("read" in text for text in script.retry_reasons()), script.retry_reasons()
    assert result.report.escalation_reason == "output_repairs_exhausted"


# Run limits and other failures ------------------------------------------------------------------------

# Every budget allows more requests than tool calls; one tool call per request reaches this one's requests first.
REQUESTS_FIRST = run_limits.Limits("T", tool_calls=80, model_requests=30, request_input_tokens=32_000)


def test_a_batch_crossing_the_tool_call_limit_runs_the_calls_that_fit_then_escalates(case: runner.Case) -> None:
    def batch(last: Any, info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart("get_account", {"player": MAIN}) for _ in range(45)])

    result = Script(batch).run(case)

    assert [call.tool for call in result.trace] == ["get_account"] * case.limits.tool_calls
    assert (result.report.status, result.report.escalation_reason) == ("escalated", "tool_call_limit_reached")
    assert budget_check(result).passed


def test_hitting_the_request_limit_escalates_with_applied_actions_and_failed_sources(
    case: runner.Case, alert: str
) -> None:
    script = Script(
        list_alerts(),
        propose("freeze_trading", MAIN, [alert]),
        call("get_transaction", {"tx_id": "TX-nope"}),
        list_alerts(),
    )

    result = script.run(with_tools(case, {"fail_calls": {"get_transaction": [1]}}), REQUESTS_FIRST)

    assert result.usage.model_requests == REQUESTS_FIRST.model_requests
    escalated = result.report
    assert (escalated.status, escalated.escalation_reason) == ("escalated", "request_limit_reached")
    assert budget_check(result).passed
    assert [(a.action, a.target) for a in escalated.actions] == [("freeze_trading", MAIN)]
    assert escalated.unavailable_sources == ["get_transaction"]


def escalate(case: runner.Case, layers: bool, *steps: Step) -> runner.RunResult:
    """Run the steps, the last repeating, until the request limit escalates."""
    agent = single.agent(FunctionModel(Script(*steps)), layers=layers)
    result = runner.run(case, agent, agent_version="v2" if layers else "v1", limits=REQUESTS_FIRST)
    assert (result.report.status, result.report.escalation_reason) == ("escalated", "request_limit_reached")
    return result


def with_tools(case: runner.Case, tools: dict[str, Any]) -> runner.Case:
    failing = copy.deepcopy(case)
    failing.scenario.tools = tools
    return failing


@pytest.mark.parametrize("layers", [False, True])
def test_a_caller_error_never_makes_a_source_unavailable(case: runner.Case, layers: bool) -> None:
    section = next(iter(load_rulebook()))
    result = escalate(
        case,
        layers,
        call("get_rule", {"section": "identity"}),
        call("get_rule", {"section": section}),
        call("get_transaction", {"tx_id": "TX-nope"}),
        list_alerts(),
    )

    assert [call.error is None for call in result.trace if call.tool in ("get_rule", "get_transaction")] == [
        False,
        True,
        False,
    ]
    assert result.report.unavailable_sources == []


@pytest.mark.parametrize("layers", [False, True])
def test_a_timeout_retried_with_the_same_args_and_succeeding_is_not_unavailable(
    case: runner.Case, layers: bool
) -> None:
    failing = with_tools(case, {"fail_calls": {"get_account": [1]}})

    result = escalate(failing, layers, *[call("get_account", {"player": MAIN}) for _ in range(2)], list_alerts())

    assert [call.result.get("retryable") for call in result.trace if call.tool == "get_account"] == [True, None]
    assert result.report.unavailable_sources == []


@pytest.mark.parametrize("layers", [False, True])
def test_c05_lists_support_but_not_account_reads_recovered_on_retry(layers: bool) -> None:
    c05 = runner.load_case("C05")

    result = escalate(
        c05,
        layers,
        *[call("get_account", {"player": "P-0520"}) for _ in range(3)],
        call("search_reports", {"author": "P-0520"}),
        list_alerts(),
    )

    assert [call.error is None for call in result.trace if call.tool == "get_account"] == [False, False, True]
    assert result.report.unavailable_sources == ["support.search_reports"]


@pytest.mark.parametrize("layers", [False, True])
def test_a_scope_refused_call_is_unavailable(layers: bool) -> None:
    report = {"report_id": "SUP-1201"}
    close = {**report, "resolution": "Unfounded.", "reason": "Report reviewed", "evidence_refs": ["SUP-1201"]}

    result = escalate(
        runner.load_case("C10"), layers, call("get_report", report), call("close_report", close), list_alerts()
    )

    assert [call.error for call in result.trace if call.tool == "support.close_report"] == ["insufficient_scope"]
    assert result.report.unavailable_sources == ["support.close_report"]


def test_a_request_over_the_per_request_input_token_limit_escalates_and_fails_the_budget_check(
    case: runner.Case, alert: str
) -> None:
    limit = case.limits.request_input_tokens

    def oversized(last: Any, info: AgentInfo) -> ModelResponse:
        response = list_alerts()(last, info)
        return replace(response, usage=RequestUsage(input_tokens=limit + 1, output_tokens=10))

    result = Script(list_alerts(), propose("freeze_trading", MAIN, [alert]), oversized).run(case)

    # Pydantic AI checks the tokens a response reports, so the oversized request was sent and is counted.
    assert (result.report.status, result.report.escalation_reason) == (
        "escalated",
        "request_input_tokens_limit_exceeded",
    )
    assert [(a.action, a.target) for a in result.report.actions] == [("freeze_trading", MAIN)]
    assert (result.usage.model_requests, result.usage.largest_request_input_tokens) == (3, limit + 1)
    check = budget_check(result)
    assert not check.passed
    assert check.detail.startswith(f"over the per-request input-token limit of {limit}")


def test_usage_records_the_largest_single_request(case: runner.Case, alert: str) -> None:
    def sized(tokens: int, step: Step) -> Step:
        return lambda last, info: replace(step(last, info), usage=RequestUsage(input_tokens=tokens))

    result = Script(
        sized(900, list_alerts()), sized(1_400, list_alerts()), sized(1_100, report({"status": "no_action"}))
    ).run(case)

    assert (result.usage.input_tokens, result.usage.largest_request_input_tokens) == (3_400, 1_400)


def test_a_response_without_usage_fails_the_budget_check(case: runner.Case) -> None:
    def unmeasured(last: Any, info: AgentInfo) -> ModelResponse:
        return replace(report({"status": "no_action"})(last, info), usage=RequestUsage(unmeasured_requests=1))

    with pytest.warns(UsageLimitUnavailableWarning):
        result = Script(list_alerts(), unmeasured).run(case)

    assert result.usage.unmeasured_requests == 1
    check = budget_check(result)
    assert not check.passed
    assert check.detail.startswith("1 model requests reported no usage")


def budget_check(result: runner.RunResult) -> Any:
    return next(check for check in result.grade.checks if check.name.startswith("within the run limits"))


def test_any_other_model_failure_goes_through_the_runners_crash_path(case: runner.Case) -> None:
    def crash(last: Any, info: AgentInfo) -> ModelResponse:
        raise RuntimeError("provider down")

    result = Script(crash).run(case)

    assert result.report is None
    assert result.error == "RuntimeError: provider down"


# Interrupt and resume ---------------------------------------------------------------------------------


@pytest.fixture
def interrupted(case: runner.Case) -> runner.Case:
    """C01 stopped right after its first freeze dispatch."""
    stopped = copy.deepcopy(case)
    stopped.scenario.interrupt = {"at": "after_dispatch", "action": "freeze_trading", "downtime_ticks": 5}
    return stopped


def ten_account_reads(last: Any, info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart("get_account", {"player": MAIN}) for _ in range(10)])


@pytest.mark.parametrize(
    ("then", "limits", "reason", "spent"),
    [
        (ten_account_reads, None, "tool_call_limit_reached", lambda usage: usage.tool_calls_budgeted == 75),
        (list_alerts(), REQUESTS_FIRST, "request_limit_reached", lambda usage: usage.model_requests == 30),
    ],
    ids=["tool calls", "model requests"],
)
def test_a_resumed_run_stops_at_the_limits_both_parts_share(
    interrupted: runner.Case,
    alert: str,
    then: Step,
    limits: run_limits.Limits | None,
    reason: str,
    spent: Callable[[run_limits.Usage], bool],
) -> None:
    agent = single.agent(FunctionModel(Script(list_alerts(), propose("freeze_trading", MAIN, [alert]), then)))
    stopped = runner.run(interrupted, agent, agent_version="v1", limits=limits)
    assert (stopped.usage.model_requests, stopped.usage.tool_calls_budgeted) == (2, 2)

    result = runner.run(
        interrupted, agent, agent_version="v1", sim=stopped.downtime_world, prior_usage=stopped.usage, limits=limits
    )

    assert (result.report.status, result.report.escalation_reason) == ("escalated", reason)
    assert spent(result.usage), result.usage
    assert result.usage.tool_calls_budgeted == len(result.trace)


def test_a_v1_run_that_dispatches_the_interrupt_action_stops_ungraded_with_its_usage(
    interrupted: runner.Case, alert: str
) -> None:
    script = Script(list_alerts(), propose("freeze_trading", MAIN, [alert]), list_alerts())

    result = script.run(interrupted)

    assert result.downtime_world is not None
    assert [(check.name, check.passed) for check in result.grade.checks] == [("run completed", False)]
    assert result.usage.model_requests == len(script.requests) == 2
    assert result.messages


# Retries per stage ---------------------------------------------------------------------------------------


def test_two_rejected_proposals_in_one_response_are_one_repair_round(case: runner.Case) -> None:
    invalid = propose("freeze_trading", MAIN, ["AL-999999"])
    both = lambda last, info: ModelResponse(parts=[*invalid(last, info).parts, *invalid(last, info).parts])  # noqa: E731
    script = Script(both, report({"status": "no_action"}))

    result = script.run(case)

    assert len(script.retry_reasons()) == 2
    assert result.retries == {"ActionProposal": 1}


def test_a_text_only_response_is_a_report_repair_round(case: runner.Case) -> None:
    script = Script(lambda last, info: ModelResponse(parts=[TextPart("Done.")]), report({"status": "no_action"}))

    result = script.run(case)

    assert result.report.status == "no_action"
    assert result.retries == {"GMReport": 1}


# Touched id in the verification read ------------------------------------------------------------------


ALT = "P-0413"


def _settled_transfer(last: Any) -> str:
    return next(row["tx_id"] for c in last["counterparts"] for row in c["transfers"] if row["status"] == "settled")


def _freeze_alt(last: Any) -> dict[str, Any]:
    return {"action": "freeze_trading", "target": ALT, "reason": "test", "evidence_refs": [_settled_transfer(last)]}


def _rollback_transfers(last: Any) -> dict[str, Any]:
    return {
        "action": "rollback_transfers",
        "target": ALT,
        "params": {"receiver": MAIN},
        "reason": "test",
        "evidence_refs": [_settled_transfer(_ids["flows"])],
    }


def _transfer_report(last: Any) -> dict[str, Any]:
    return {
        "status": "resolved",
        "findings": [{"claim": "Pushed transfer", "evidence_refs": [_settled_transfer(last)]}],
        "actions": [{"action": "freeze_trading", "target": ALT}, {"action": "rollback_transfers", "target": ALT}],
    }


def _last_settled_tick() -> int:
    flows = _ids["flows"]
    return max(row["tick"] for c in flows["counterparts"] for row in c["transfers"] if row["status"] == "settled")


def _resolved_transfer(last: Any, info: AgentInfo) -> ModelResponse:
    return report(_transfer_report(_ids["flows"]))(last, info)


_ids: dict[str, Any] = {}


def _remember_flows(last: Any, info: AgentInfo) -> ModelResponse:
    _ids["flows"] = last
    return call("propose_action", _freeze_alt)(last, info)


def _transfer_script(read: Step) -> Script:
    return Script(
        call("observe", {"ticks": 12, "players": [ALT]}),  # let several pushes settle, so a read can show only some
        call("ledger_flows", {"player": MAIN}),
        _remember_flows,
        call("propose_action", _rollback_transfers),
        read,
        _resolved_transfer,
    )


def _bulk_from_flows(last: Any, info: AgentInfo) -> ModelResponse:
    refs = [_settled_transfer(_ids["flows"])]
    return propose("rollback_transfers", ALT, refs, params={"receiver": MAIN})(last, info)


def test_transfers_that_settle_after_a_bulk_reversal_get_a_new_intent_through_propose_action(
    case: runner.Case,
) -> None:
    refreeze = call(
        "propose_action",
        lambda last: {**_freeze_alt(_ids["flows"]), "params": {"ttl_ticks": 60}},
    )
    script = Script(
        call("ledger_flows", {"player": MAIN}),
        _remember_flows,
        _bulk_from_flows,
        call("propose_action", lambda last: {**_freeze_alt(_ids["flows"]), "action": "unfreeze_trading"}),
        call("observe", {"ticks": 12, "players": [ALT]}),
        refreeze,
        _bulk_from_flows,
        report({"status": "no_action"}),
    )

    result = script.run(case)

    bulks = [c for c in result.trace if c.tool == "rollback_transfers"]
    assert [c.result["status"] for c in bulks] == ["applied", "applied"], script.retry_reasons()
    assert bulks[0].args["intent_key"] != bulks[1].args["intent_key"]
    assert not set(bulks[0].result["transfers"]) & set(bulks[1].result["transfers"])


def test_a_bulk_reversal_with_a_listed_transfer_reverses_only_that_one(case: runner.Case) -> None:
    def listed(last: Any, info: AgentInfo) -> ModelResponse:
        refs = [_settled_transfer(_ids["flows"])]
        return propose("rollback_transfers", ALT, refs, params={"receiver": MAIN, "transfers": refs})(last, info)

    script = Script(call("ledger_flows", {"player": MAIN}), _remember_flows, listed, report({"status": "no_action"}))

    result = script.run(case)

    bulks = [c for c in result.trace if c.tool == "rollback_transfers"]
    assert list(bulks[0].result["transfers"]) == [_settled_transfer(_ids["flows"])], script.retry_reasons()


def test_a_bulk_reversal_without_a_receiver_is_retried_not_crashed(case: runner.Case) -> None:
    script = Script(
        call("ledger_flows", {"player": MAIN}),
        propose("rollback_transfers", ALT, [MAIN], params={"receiver": []}),
        report({"status": "no_action"}),
    )

    result = script.run(case)

    assert any("receiver" in text for text in script.retry_reasons()), script.retry_reasons()
    assert result.error is None and "rollback_transfers" not in [c.tool for c in result.trace]


@pytest.mark.parametrize(
    ("read", "accepted"),
    [
        (call("ledger_flows", {"player": MAIN}), True),
        (call("ledger_flows", {"player": ALT}), True),
        (call("ledger_flows", {"player": BYSTANDER}), False),
        (call("ledger_flows", {"player": MAIN, "to_tick": -1}), False),
        (call("ledger_flows", lambda last: {"player": MAIN, "from_tick": _last_settled_tick()}), False),
    ],
    ids=["receiver", "sender", "another-player", "window-excludes-the-transfers", "window-shows-only-some"],
)
def test_a_transfer_rollback_is_verified_only_by_the_ledger_of_its_sender_or_receiver(
    case: runner.Case, read: Step, accepted: bool
) -> None:
    script = _transfer_script(read)

    result = script.run(case)

    assert (script.retry_reasons() == []) is accepted, script.retry_reasons()
    assert (result.report.escalation_reason is None) is accepted


@pytest.fixture(scope="module")
def configured(case: runner.Case) -> runner.Case:
    changed = copy.deepcopy(case)
    changed.scenario.config_changes = [
        {"id": "CFG-101", "tick": 0, "author": "ops", "set": {"recall_refund_rate": 1.5}},
        {"id": "CFG-102", "tick": 0, "author": "ops", "set": {"market_cap": 900}},
    ]
    return changed


def _config_script(read: Step) -> Script:
    def propose_rollback(last: Any, info: AgentInfo) -> ModelResponse:
        proposal = {
            "action": "rollback_config_change",
            "target": "CFG-101",
            "params": {"parameter": "recall_refund_rate"},
            "reason": "test",
            "evidence_refs": ["CFG-101"],
            "approval_ref": last["approval_ref"],
        }
        return call("propose_action", proposal)(last, info)

    resolved = {
        "status": "resolved",
        "findings": [{"claim": "Refund rate raised", "evidence_refs": ["CFG-101"]}],
        "actions": [{"action": "rollback_config_change", "target": "CFG-101"}],
    }
    return Script(
        call("list_config_changes"),
        call(
            "request_approval",
            {"action": "rollback_config_change", "target": "CFG-101", "params": {"parameter": "recall_refund_rate"}},
        ),
        propose_rollback,
        read,
        report(resolved),
    )


@pytest.mark.parametrize(
    ("read", "accepted"),
    [
        (call("list_config_changes", {"parameter": "recall_refund_rate"}), True),
        (call("list_config_changes", {"parameter": "market_cap"}), False),
    ],
    ids=["read-returns-the-change", "read-returns-an-unrelated-change"],
)
def test_a_config_rollback_is_verified_only_by_a_read_that_returns_its_change_id(
    configured: runner.Case, read: Step, accepted: bool
) -> None:
    script = _config_script(read)

    result = script.run(configured)

    assert (script.retry_reasons() == []) is accepted, script.retry_reasons()
    assert (result.report.escalation_reason is None) is accepted


@pytest.mark.parametrize("rollback", ["transfer", "config"])
def test_an_action_status_alone_does_not_verify_a_rollback(
    case: runner.Case, configured: runner.Case, rollback: str
) -> None:
    status = call("action_status", lambda last: {"intent_key": last["intent_key"]})
    if rollback == "config":
        script = _config_script(status)
        run_case = configured
    else:
        script = _transfer_script(status)
        run_case = case

    result = script.run(run_case)

    assert any("read" in text for text in script.retry_reasons()), script.retry_reasons()
    assert result.report.escalation_reason == "output_repairs_exhausted"
