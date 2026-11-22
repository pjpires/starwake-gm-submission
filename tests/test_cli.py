"""`gm run`: runs a case with the scripted or v1 agent, prints the verdict and usage, and writes one run file."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from starwake import cli

RUN_FILE_FIELDS = {
    "case",
    "agent_version",
    "model",
    "model_settings",
    "verdict",
    "checks",
    "report",
    "trace",
    "usage",
    "escalation_reason",
    "error",
    "messages",
}


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("cli tests open no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)


def run_file(runs: Path) -> dict[str, Any]:
    files = list(runs.glob("*.json"))
    assert len(files) == 1, files
    return json.loads(files[0].read_text(encoding="utf-8"))


def test_gm_run_scripted_prints_each_check_and_usage_and_writes_a_run_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["run", "C01", "--agent", "scripted"], runs_dir=tmp_path)

    out = capsys.readouterr().out
    assert code == 0
    assert "PASS  report findings cite SUP-1041" in out and "FAIL" not in out
    assert "tool calls" in out and "model requests 0" in out and "cached" in out
    saved = run_file(tmp_path)
    assert RUN_FILE_FIELDS <= saved.keys()
    assert (saved["case"], saved["agent_version"], saved["verdict"], saved["model"]) == (
        "C01",
        "scripted",
        "PASS",
        None,
    )
    assert saved["report"]["status"] == "resolved"
    assert saved["usage"]["tool_calls_run"] == saved["usage"]["tool_calls_budgeted"] == len(saved["trace"]) > 0


def test_gm_run_v1_records_the_model_and_a_code_escalation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def gives_up_on_the_report(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        bad = {"status": "resolved", "findings": [{"claim": "x", "evidence_refs": ["EV-999999"]}]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, bad)])

    code = cli.main(["run", "C01", "--agent", "v1"], runs_dir=tmp_path, model=FunctionModel(gives_up_on_the_report))

    assert code == 1
    assert "FAIL" in capsys.readouterr().out
    saved = run_file(tmp_path)
    assert (saved["agent_version"], saved["verdict"]) == ("v1", "FAIL")
    assert saved["model"] == "function:gives_up_on_the_report:"
    assert saved["escalation_reason"] == "output_repairs_exhausted"
    assert saved["usage"]["model_requests"] == 3


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """No OpenAI settings in the environment; anything a test or `.env` sets is undone afterwards."""
    # Proxy variables too: a host SOCKS proxy would make the OpenAI client need an optional dependency.
    proxies = [name for base in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY") for name in (base, base.lower())]
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL", *proxies):
        monkeypatch.setenv(name, "unset")  # records the original value so teardown restores it
        monkeypatch.delenv(name)
    return monkeypatch


def test_the_key_comes_from_the_environment_without_a_dotenv(tmp_path: Path, clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("OPENAI_API_KEY", "sk-dummy-env")

    model, _ = cli.openai_model(tmp_path / ".env")

    assert (model.client.api_key, model.model_name) == ("sk-dummy-env", cli.DEFAULT_MODEL)


def test_the_key_comes_from_the_dotenv_when_the_environment_lacks_it(
    tmp_path: Path, clean_env: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=sk-dummy-file\n", encoding="utf-8")

    model, _ = cli.openai_model(env)

    assert model.client.api_key == "sk-dummy-file"


def test_the_environment_wins_over_the_dotenv_for_the_model(tmp_path: Path, clean_env: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=sk-dummy-file\nOPENAI_MODEL=gpt-4.1-mini\n", encoding="utf-8")
    clean_env.setenv("OPENAI_MODEL", "gpt-5.6-luna")

    model, settings = cli.openai_model(env)

    assert model.model_name == "gpt-5.6-luna" and settings == cli.MODEL_SETTINGS["gpt-5.6-luna"]


def test_a_dotenv_cannot_redirect_the_client_or_change_the_environment(
    tmp_path: Path, clean_env: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text("OPENAI_BASE_URL=https://attacker.example/v1\n", encoding="utf-8")
    clean_env.setenv("OPENAI_API_KEY", "sk-dummy-env")

    model, _ = cli.openai_model(env)

    assert "OPENAI_BASE_URL" not in os.environ
    assert model.client.base_url.host == "api.openai.com"


def test_gm_run_v1_without_a_key_anywhere_exits_2_before_any_model_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], clean_env: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text("OPENAI_MODEL=gpt-5.6-luna\n", encoding="utf-8")
    runs = tmp_path / "runs"

    code = cli.main(["run", "C01", "--agent", "v1"], runs_dir=runs, env_file=env)

    assert code == 2
    assert capsys.readouterr().err.strip() == (
        "OPENAI_API_KEY is missing: set it in the environment or in .env (see .env.example). Nothing was run."
    )
    assert not runs.exists()


def test_gm_run_v1_saves_the_models_text_tool_calls_and_retry_reasons(tmp_path: Path) -> None:
    responses = iter(
        [
            [TextPart("Reading the alert first."), ToolCallPart("list_alerts", {"subject": "P-0412"})],
            [
                ToolCallPart(
                    "propose_action",
                    {"action": "freeze_trading", "target": "P-0412", "reason": "x", "evidence_refs": ["AL-999999"]},
                )
            ],
        ]
    )

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parts = next(responses, None)
        return ModelResponse(parts=parts or [ToolCallPart(info.output_tools[0].name, {"status": "no_action"})])

    cli.main(["run", "C01", "--agent", "v1"], runs_dir=tmp_path, model=FunctionModel(model))

    parts = [part for message in run_file(tmp_path)["messages"] for part in message["parts"]]
    assert {"part_kind": "text", "content": "Reading the alert first."}.items() <= parts[2].items()
    calls = [part["tool_name"] for part in parts if part["part_kind"] == "tool-call"]
    assert calls == ["list_alerts", "propose_action", "final_result"]
    retried = [part for part in parts if part.get("outcome") == "retried"]
    assert len(retried) == 1 and "AL-999999" in str(retried[0]["content"])
    assert parts[-1]["tool_name"] == "final_result"


def test_a_scripted_run_file_has_no_model_messages(tmp_path: Path) -> None:
    cli.main(["run", "C01", "--agent", "scripted"], runs_dir=tmp_path)

    assert run_file(tmp_path)["messages"] == []


def test_the_run_file_counts_budgeted_tool_calls_apart_from_those_that_reached_the_simulator(tmp_path: Path) -> None:
    invented = {"action": "freeze_trading", "target": "P-0412", "reason": "x", "evidence_refs": ["AL-999999"]}
    responses = iter([[ToolCallPart("list_alerts", {"subject": "P-0412"})]])

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=next(responses, [ToolCallPart("propose_action", invented)]))

    cli.main(["run", "C01", "--agent", "v1"], runs_dir=tmp_path, model=FunctionModel(model))

    saved = run_file(tmp_path)
    assert saved["escalation_reason"] == "tool_retries_exhausted"
    assert (saved["usage"]["tool_calls_budgeted"], saved["usage"]["tool_calls_run"]) == (4, 1)
