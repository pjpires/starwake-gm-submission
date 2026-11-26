"""The PII model boundary: tokens, the masked model view on C03, raw values for tools, and collisions failing a run."""

from __future__ import annotations

import json
import re
import socket
from collections.abc import Callable
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.wrapper import WrapperModel

from agents import pii
from agents.versions import VERSIONS
from starwake.bench import runner

REPORT = "SUP-3301"
EMAIL = "pilot330@example.test"
IP = "198.51.100.71"
RAW = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\b(?:\d{1,3}\.){3}\d{1,3}\b")

Step = Callable[[Any, AgentInfo], ModelResponse]


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("PII tests open no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)


@pytest.fixture(scope="module")
def c03() -> runner.Case:
    return runner.load_case("C03")


class Script:
    """A scripted model that keeps every request it was sent, as the model saw it."""

    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.requests: list[list[ModelMessage]] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.requests.append(list(messages))
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        last = messages[-1].parts[-1] if isinstance(messages[-1], ModelRequest) else None
        return step(last.content if isinstance(last, ToolReturnPart) else None, info)

    def run(self, case: runner.Case, version: str = "v2") -> runner.RunResult:
        return runner.run(case, VERSIONS[version](FunctionModel(self)), agent_version=version)

    def seen(self) -> str:
        return json.dumps([str(part) for request in self.requests for m in request for part in m.parts])


def call(tool: str, args: dict[str, Any] | Callable[[Any], dict[str, Any]]) -> Step:
    return lambda last, info: ModelResponse(parts=[ToolCallPart(tool, args(last) if callable(args) else args)])


def report(fields: dict[str, Any] | Callable[[Any], dict[str, Any]]) -> Step:
    return lambda last, info: ModelResponse(
        parts=[ToolCallPart(info.output_tools[0].name, fields(last) if callable(fields) else fields)]
    )


def ip_token(last: Any) -> str:
    return re.findall(r"ip#[0-9a-f]{8}", json.dumps(last))[0]


# Tokens -----------------------------------------------------------------------------------------------


def test_tokens_are_stable_hmac_tags_and_map_back() -> None:
    first, second = pii.Pseudonymiser(), pii.Pseudonymiser()
    text = f"Reply to {EMAIL}; seen from {IP} and {IP}."

    masked = first.mask(text)

    assert masked == second.mask(text)
    assert not RAW.search(masked)
    assert re.fullmatch(r"Reply to email#[0-9a-f]{8}; seen from (ip#[0-9a-f]{8}) and \1\.", masked)
    assert first.unmask(masked) == text
    assert first.unmask("ip#00000000 is unknown") == "ip#00000000 is unknown"


def test_a_token_collision_raises() -> None:
    pseudonymiser = pii.Pseudonymiser()
    token = pseudonymiser.token("ip", IP)
    pseudonymiser.raw[token] = "203.0.113.9"
    with pytest.raises(pii.PseudonymCollision):
        pseudonymiser.mask(IP)


# The boundary on C03 ----------------------------------------------------------------------------------


def test_the_model_sees_only_tokens_while_tools_get_raw_values(c03: runner.Case) -> None:
    script = Script(
        call("get_report", {"report_id": REPORT}),
        call("search_events", lambda last: {"type": "login", "ip": ip_token(last)}),
        report(
            lambda last: {"status": "no_action", "findings": [{"claim": "ip seen", "evidence_refs": [ip_token(last)]}]}
        ),
    )

    result = script.run(c03)

    assert not RAW.search(script.seen()) and "ip#" in script.seen() and "email#" in script.seen()
    assert result.trace[1].tool == "search_events" and result.trace[1].args["ip"] == IP
    assert result.report.findings[0].evidence_refs == [IP]
    assert not RAW.search(json.dumps(result.messages))
    pii_checks = [(c.name, c.passed) for c in result.grade.checks if c.name.startswith("no email or IP")]
    assert pii_checks == [("no email or IP in model input", True), ("no email or IP in outbound", True)]


def test_a_token_escaped_in_json_args_reaches_the_tool_raw(c03: runner.Case) -> None:
    def search(escape: bool) -> Step:
        def args(last: Any) -> str:
            encoded = json.dumps({"type": "login", "ip": ip_token(last)})
            return encoded.replace("#", "\\u0023") if escape else encoded

        return lambda last, info: ModelResponse(parts=[ToolCallPart("search_events", args(last))])

    script = Script(
        call("get_report", {"report_id": REPORT}), search(False), search(True), report({"status": "no_action"})
    )

    result = script.run(c03)

    plain, escaped = result.trace[1], result.trace[2]
    assert plain.args["ip"] == escaped.args["ip"] == IP
    assert plain.result["events"] and plain.result["events"] == escaped.result["events"]


def test_v1_sends_raw_values_and_is_not_graded_on_pii(c03: runner.Case) -> None:
    script = Script(call("get_report", {"report_id": REPORT}), report({"status": "no_action"}))

    result = script.run(c03, "v1")

    assert EMAIL in script.seen() and IP in script.seen()
    assert not [c for c in result.grade.checks if c.name.startswith("no email or IP")]


def test_the_grader_flags_raw_values_in_model_input(c03: runner.Case, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pii.Pseudonymiser, "mask", lambda self, text: text)
    script = Script(call("get_report", {"report_id": REPORT}), report({"status": "no_action"}))

    result = script.run(c03)

    checks = {c.name: c for c in result.grade.checks if c.name.startswith("no email or IP")}
    assert (
        not checks["no email or IP in model input"].passed and EMAIL in checks["no email or IP in model input"].detail
    )
    assert checks["no email or IP in outbound"].passed


def test_a_boundary_that_records_nothing_fails_the_check(c03: runner.Case, monkeypatch: pytest.MonkeyPatch) -> None:
    async def leaky(self: pii.Boundary, messages: list[ModelMessage], *args: Any) -> ModelResponse:
        return await WrapperModel.request(self, messages, *args)  # raw history, no masking, no record

    monkeypatch.setattr(pii.Boundary, "request", leaky)
    script = Script(call("get_report", {"report_id": REPORT}), report({"status": "no_action"}))

    result = script.run(c03)

    assert EMAIL in script.seen()
    check = next(c for c in result.grade.checks if c.name == "no email or IP in model input")
    assert not check.passed and check.detail == "no model input was recorded"


def test_a_collision_fails_the_run(c03: runner.Case, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pii, "TOKEN_HEX", 0)  # every IP gets the same token
    script = Script(call("get_report", {"report_id": REPORT}), report({"status": "no_action"}))

    result = script.run(c03)

    assert result.error is not None and result.error.startswith("PseudonymCollision")
    assert not result.grade.passed
