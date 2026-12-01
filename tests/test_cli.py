"""`gm run`: runs a case with the scripted or v1 agent, prints the verdict and usage, and writes one run file."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agents import builder
from agents.scripted import c07
from starwake.bench import cli, provenance, runner
from starwake.ops import run_limits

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


@pytest.fixture
def clean_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Model runs refuse a working tree with changes; tests that are about something else run as if it were clean."""
    monkeypatch.setattr(provenance, "code_revision", lambda repo: {"sha": "0" * 40, "dirty": False})


def run_file(runs: Path) -> dict[str, Any]:
    files = list(runs.glob("*.json"))
    assert len(files) == 1, files
    return json.loads(files[0].read_text(encoding="utf-8"))


def test_gm_run_scripted_prints_a_run_line_and_a_total_and_writes_a_run_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["run", "C01", "--agent", "scripted"], runs_dir=tmp_path)

    run_line, total = capsys.readouterr().out.splitlines()
    assert code == 0
    assert run_line.startswith("C01 scripted 1/1: PASS | tool calls ") and "FAIL" not in run_line
    assert "model requests 0" in run_line and "cached" in run_line and "cost $0.0000" in run_line
    assert total.startswith("total C01 scripted: 1/1 PASS")
    saved = run_file(tmp_path)
    assert run_line.endswith(f"| {next(tmp_path.glob('*.json'))}")
    assert RUN_FILE_FIELDS <= saved.keys()
    assert (saved["case"], saved["agent_version"], saved["verdict"], saved["model"]) == (
        "C01",
        "scripted",
        "PASS",
        None,
    )
    assert saved["report"]["status"] == "resolved"
    assert saved["usage"]["tool_calls_run"] == saved["usage"]["tool_calls_budgeted"] == len(saved["trace"]) > 0


@pytest.mark.usefixtures("clean_tree")
def test_gm_run_v1_records_the_model_and_a_code_escalation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def gives_up_on_the_report(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        bad = {"status": "resolved", "findings": [{"claim": "x", "evidence_refs": ["EV-999999"]}]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, bad)])

    code = cli.main(["run", "C01", "--agent", "v1"], runs_dir=tmp_path, model=FunctionModel(gives_up_on_the_report))

    assert code == 1
    run_line = capsys.readouterr().out.splitlines()[0]
    saved = run_file(tmp_path)
    failed = "; ".join(check["name"] for check in saved["checks"] if not check["passed"])
    assert ": FAIL |" in run_line and "| escalated by code: output_repairs_exhausted |" in run_line
    assert f"| failed: {failed} |" in run_line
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
    env.write_text("OPENAI_API_KEY=sk-dummy-file\nOPENAI_MODEL=model-from-dotenv\n", encoding="utf-8")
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


@pytest.mark.usefixtures("clean_tree")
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


@pytest.mark.usefixtures("clean_tree")
def test_the_run_file_counts_budgeted_tool_calls_apart_from_those_that_reached_the_simulator(tmp_path: Path) -> None:
    invented = {"action": "freeze_trading", "target": "P-0412", "reason": "x", "evidence_refs": ["AL-999999"]}
    responses = iter([[ToolCallPart("list_alerts", {"subject": "P-0412"})]])

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=next(responses, [ToolCallPart("propose_action", invented)]))

    cli.main(["run", "C01", "--agent", "v1"], runs_dir=tmp_path, model=FunctionModel(model))

    saved = run_file(tmp_path)
    assert saved["escalation_reason"] == "tool_retries_exhausted"
    assert (saved["usage"]["tool_calls_budgeted"], saved["usage"]["tool_calls_run"]) == (4, 1)


def run_files(runs: Path) -> list[dict[str, Any]]:
    records = [json.loads(path.read_text(encoding="utf-8")) for path in runs.glob("*.json")]
    return sorted(records, key=lambda record: record["run_index"])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_gm_run_repeat_writes_one_run_file_per_run_under_one_batch_id_and_prints_a_total(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Mock()
    clock.now.return_value = datetime(2026, 11, 23, tzinfo=UTC)
    monkeypatch.setattr(cli, "datetime", clock)
    code = cli.main(["run", "C01", "--agent", "scripted", "--repeat", "2"], runs_dir=tmp_path)

    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    first, second = run_files(tmp_path)
    assert first["batch_id"] == second["batch_id"] and first["batch_id"]
    assert [first["run_index"], second["run_index"], first["runs_in_batch"]] == [1, 2, 2]
    assert [line.split(":")[0] for line in lines] == ["C01 scripted 1/2", "C01 scripted 2/2", "total C01 scripted"]
    calls = first["usage"]["tool_calls_run"] + second["usage"]["tool_calls_run"]
    assert lines[2].startswith(f"total C01 scripted: 2/2 PASS | tool calls {calls} budgeted, {calls} run |")
    per_run = f"{first['usage']['tool_calls_budgeted']}, {second['usage']['tool_calls_budgeted']}"
    assert f"| budgeted tool calls per run {per_run}, scripted {first['usage']['tool_calls_budgeted']} |" in lines[2]
    assert "list prices" in lines[2] and first["batch_id"] in lines[2]


def test_writing_the_same_run_twice_preserves_the_first_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Mock()
    clock.now.return_value = datetime(2026, 11, 23, tzinfo=UTC)
    monkeypatch.setattr(cli, "datetime", clock)
    record = {"case": "C01", "agent_version": "v1", "batch_id": "batch", "run_index": 1, "verdict": "PASS"}
    path = cli.write_run_file(tmp_path, record)

    with pytest.raises(FileExistsError):
        cli.write_run_file(tmp_path, {**record, "verdict": "FAIL"})

    assert json.loads(path.read_text(encoding="utf-8")) == record


def test_gm_run_repeat_below_one_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as refused:
        cli.main(["run", "C01", "--agent", "scripted", "--repeat", "0"], runs_dir=tmp_path)

    assert refused.value.code == 2
    assert "--repeat: must be at least 1" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.json"))


def test_identical_runs_record_the_same_revision_lock_case_files_seed_start_state_and_limits(tmp_path: Path) -> None:
    cli.main(["run", "C01", "--agent", "scripted", "--repeat", "2"], runs_dir=tmp_path)

    first, second = run_files(tmp_path)
    provenance = (
        "code_revision",
        "lock_hash",
        "catalog_lock_hash",
        "scenario_hash",
        "checks_hash",
        "seed",
        "initial_state_hash",
        "limits",
    )
    assert {key: first[key] for key in provenance} == {key: second[key] for key in provenance}
    root = cli.runner.REPO_ROOT
    assert first["lock_hash"] == sha256(root / "uv.lock")
    assert first["catalog_lock_hash"] == sha256(root / "agents" / "catalog.lock.json")
    assert first["scenario_hash"] == sha256(root / "cases" / "C01" / "scenario.yaml")
    assert first["checks_hash"] == sha256(root / "checks" / "C01.yaml")
    assert first["seed"] == 101 and len(first["initial_state_hash"]) == 64
    assert set(first["code_revision"]) == {"sha", "dirty"}
    assert first["limits"] == {
        "budget": "M",
        "tool_calls": 75,
        "model_requests": 80,
        "request_input_tokens": 32_000,
        "retries": None,
    }
    assert first["elapsed_ticks"] == first["run_end_tick"] - first["start_tick"] > 0


def test_a_changed_scenario_file_changes_its_hash_and_the_start_state_hash(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "cases").mkdir(parents=True)
    shutil.copytree(cli.runner.REPO_ROOT / "cases" / "C01", root / "cases" / "C01")
    shutil.copytree(cli.runner.REPO_ROOT / "checks", root / "checks")
    scenario = root / "cases" / "C01" / "scenario.yaml"
    scenario.write_text(scenario.read_text(encoding="utf-8").replace("seed: 101", "seed: 102"), encoding="utf-8")

    cli.main(["run", "C01", "--agent", "scripted"], runs_dir=tmp_path / "original")
    cli.main(["run", "C01", "--agent", "scripted"], runs_dir=tmp_path / "changed", cases_root=root)

    original, changed = run_file(tmp_path / "original"), run_file(tmp_path / "changed")
    assert changed["scenario_hash"] == sha256(scenario) != original["scenario_hash"]
    assert changed["initial_state_hash"] != original["initial_state_hash"]
    assert (changed["seed"], changed["checks_hash"]) == (102, original["checks_hash"])


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_the_code_revision_is_the_commit_and_whether_the_tree_has_changes(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    git(tmp_path, "add", "code.py")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "init")
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout

    git(tmp_path, "config", "status.showUntrackedFiles", "no")

    clean = provenance.code_revision(tmp_path)
    (tmp_path / "new.py").write_text("y = 1\n", encoding="utf-8")
    untracked = provenance.code_revision(tmp_path)
    (tmp_path / "new.py").unlink()
    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")

    assert clean == {"sha": head.strip(), "dirty": False}
    assert untracked == {"sha": head.strip(), "dirty": True}
    assert provenance.code_revision(tmp_path) == {"sha": head.strip(), "dirty": True}


def test_an_export_inside_a_git_checkout_has_no_code_revision(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("exported/\n", encoding="utf-8")
    git(tmp_path, "add", ".gitignore")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "init")
    exported = tmp_path / "exported"
    exported.mkdir()
    (exported / "code.py").write_text("x = 1\n", encoding="utf-8")

    assert provenance.code_revision(exported) is None


def test_gm_run_hashes_yaml_dates_and_timestamps(tmp_path: Path) -> None:
    root = tmp_path / "case-root"
    scenario_dir = root / "cases" / "C01"
    scenario_dir.mkdir(parents=True)
    (root / "checks").mkdir()
    source = runner.REPO_ROOT / "cases" / "C01" / "scenario.yaml"
    (scenario_dir / "scenario.yaml").write_text(
        source.read_text(encoding="utf-8") + "\nconfig: {upgrade_date: 2026-11-23, cutoff: 2026-11-24T10:00:00Z}\n",
        encoding="utf-8",
    )
    shutil.copyfile(runner.REPO_ROOT / "checks" / "C01.yaml", root / "checks" / "C01.yaml")
    runs = tmp_path / "runs"

    assert cli.main(["run", "C01", "--agent", "scripted"], runs_dir=runs, cases_root=root) == 0
    assert len(run_file(runs)["initial_state_hash"]) == 64


def reports_no_action(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"status": "no_action"})])


@pytest.mark.usefixtures("clean_tree")
def test_the_total_estimates_cost_from_list_prices_for_a_priced_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = FunctionModel(reports_no_action, model_name="gpt-5.6-luna")

    cli.main(["run", "C01", "--agent", "v1", "--repeat", "2"], runs_dir=tmp_path, model=model)

    total = capsys.readouterr().out.splitlines()[-1]
    usages = [record["usage"] for record in run_files(tmp_path)]
    inputs = sum(usage["input_tokens"] for usage in usages)
    outputs = sum(usage["output_tokens"] for usage in usages)
    largest = max(usage["largest_request_input_tokens"] for usage in usages)
    assert largest > 0
    assert (
        f"input tokens {inputs} (cached 0) | largest request {largest} input tokens | output tokens {outputs}" in total
    )
    assert f"estimated cost ${(inputs * 0.20 + outputs * 1.20) / 1e6:.4f} at list prices" in total
    big = {"input_tokens": 1_000_000, "cached_input_tokens": 500_000, "output_tokens": 100_000}
    assert cli.estimated_cost("gpt-5.6-luna", big) == pytest.approx(0.5 * 0.20 + 0.5 * 0.02 + 0.1 * 1.20)


@pytest.mark.usefixtures("clean_tree")
def test_the_total_gives_no_cost_for_a_model_without_a_price(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = FunctionModel(reports_no_action)

    cli.main(["run", "C01", "--agent", "v1", "--repeat", "2"], runs_dir=tmp_path, model=model)

    lines = capsys.readouterr().out.splitlines()
    assert "cost unknown" in lines[0]
    assert "estimated cost unknown: no list price for function:reports_no_action:" in lines[-1]


def test_the_start_state_hash_is_the_world_the_agent_starts_in() -> None:
    case = runner.load_case("C01")
    seen = {}

    async def agent(ctx: Any) -> None:
        seen["hash"] = provenance.world_hash(ctx.tools.world)

    runner.run(case, agent, agent_version="v1")

    assert seen["hash"] == provenance.start_state(case.scenario)["initial_state_hash"]


@pytest.mark.parametrize("revision", [{"sha": "0" * 40, "dirty": True}, None], ids=["dirty", "outside git"])
def test_a_model_run_on_a_tree_with_changes_is_refused_unless_allowed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, revision: dict | None
) -> None:
    monkeypatch.setattr(provenance, "code_revision", lambda repo: revision)
    calls: list[str] = []

    def counts_calls(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append("request")
        return reports_no_action(messages, info)

    model = FunctionModel(counts_calls)

    refused = cli.main(["run", "C01", "--agent", "v1"], runs_dir=tmp_path / "refused", model=model)
    calls_when_refused = len(calls)
    allowed = cli.main(["run", "C01", "--agent", "v1", "--allow-dirty"], runs_dir=tmp_path / "allowed", model=model)
    scripted = cli.main(["run", "C01", "--agent", "scripted"], runs_dir=tmp_path / "scripted")

    assert refused == 2 and "--allow-dirty" in capsys.readouterr().err
    assert calls_when_refused == 0 and not (tmp_path / "refused").exists()
    assert allowed == 1 and run_file(tmp_path / "allowed")["code_revision"] == revision
    assert run_file(tmp_path / "allowed")["checks_applied"] == "v1"
    assert scripted == 0


def test_a_case_without_a_scenario_file_is_named_in_the_error() -> None:
    case = runner.load_case("C01")
    case = dataclasses.replace(case, scenario=dataclasses.replace(case.scenario, path=None))

    with pytest.raises(ValueError, match="C01"):
        cli.run_inputs(case, runner.REPO_ROOT, {})


def test_only_the_default_model_has_a_list_price() -> None:
    assert cli.PRICES_PER_MTOK.keys() == {cli.DEFAULT_MODEL}


# gm resume ------------------------------------------------------------------------------------------


def test_gm_resume_continues_the_world_an_interrupted_run_saved_and_grades_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["run", "C07a", "--agent", "scripted"], runs_dir=tmp_path) == 1
    out = capsys.readouterr().out
    assert "failed: run completed" in out
    run_id = out.split("gm resume ")[1].split()[0]
    assert (tmp_path / f"{run_id}.pkl").is_file()

    assert cli.main(["resume", run_id], runs_dir=tmp_path) == 0

    assert "C07a scripted 1/1: PASS" in capsys.readouterr().out
    (resumed,) = [path for path in tmp_path.glob("*.json") if path.stem != run_id]
    saved = json.loads(resumed.read_text(encoding="utf-8"))
    assert (saved["resumed_from"], saved["checks_applied"], saved["verdict"]) == (run_id, "all", "PASS")
    assert saved["trace"][0]["tool"] == "list_alerts" and len(saved["trace"]) == 29  # get_roles after resume included


def stopped_c07(runs: Path, capsys: pytest.CaptureFixture[str]) -> str:
    """Runs scripted C07a until its interrupt; returns the run id gm resume takes."""
    assert cli.main(["run", "C07a", "--agent", "scripted"], runs_dir=runs) == 1
    return capsys.readouterr().out.split("gm resume ")[1].split()[0]


def resumed_record(runs: Path, run_id: str) -> dict[str, Any]:
    (resumed,) = [path for path in runs.glob("*.json") if path.stem != run_id]
    return json.loads(resumed.read_text(encoding="utf-8"))


def test_gm_resume_counts_the_stopped_runs_usage_in_the_resumed_runs_totals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id = stopped_c07(tmp_path, capsys)
    stopped = tmp_path / f"{run_id}.json"
    record = json.loads(stopped.read_text(encoding="utf-8"))
    record["usage"].update(model_requests=7, input_tokens=900, output_tokens=40)
    stopped.write_text(json.dumps(record), encoding="utf-8")

    cli.main(["resume", run_id], runs_dir=tmp_path)

    usage = resumed_record(tmp_path, run_id)["usage"]
    assert (usage["model_requests"], usage["input_tokens"], usage["output_tokens"]) == (7, 900, 40)
    assert usage["tool_calls_budgeted"] == usage["tool_calls_run"] == 29


def test_gm_resume_continues_one_run_so_it_takes_no_repeat(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_id = stopped_c07(tmp_path, capsys)

    with pytest.raises(SystemExit) as refused:
        cli.main(["resume", run_id, "--repeat", "2"], runs_dir=tmp_path)

    assert refused.value.code == 2
    assert "unrecognized arguments: --repeat 2" in capsys.readouterr().err
    assert [path.stem for path in tmp_path.glob("*.json")] == [run_id]


def edit_run_file(runs: Path, run_id: str, **fields: Any) -> dict[str, Any]:
    path = runs / f"{run_id}.json"
    record = {**json.loads(path.read_text(encoding="utf-8")), **fields}
    path.write_text(json.dumps(record), encoding="utf-8")
    return record


RUN_INPUTS = ("code_revision", "lock_hash", "scenario_hash", "checks_hash", "seed", "start_tick", "initial_state_hash")


def test_gm_resume_records_what_the_stopped_run_started_from(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id = stopped_c07(tmp_path, capsys)
    stopped = edit_run_file(tmp_path, run_id, checks_hash="stopped", initial_state_hash="stopped")

    cli.main(["resume", run_id], runs_dir=tmp_path)

    resumed = resumed_record(tmp_path, run_id)
    assert {key: resumed[key] for key in (*RUN_INPUTS, "limits")} == {
        key: stopped[key] for key in (*RUN_INPUTS, "limits")
    }
    assert resumed["resumed_from"] == run_id and "resume_code_revision" not in resumed


@pytest.mark.parametrize("allow_dirty", [[], ["--allow-dirty"]], ids=["default", "allow-dirty"])
def test_gm_resume_under_other_limits_than_the_stopped_runs_is_refused_even_when_allowed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], allow_dirty: list[str]
) -> None:
    run_id = stopped_c07(tmp_path, capsys)
    edit_run_file(tmp_path, run_id, limits={**run_limits.BUDGETS["M"].record(), "retries": None})

    assert cli.main(["resume", run_id, *allow_dirty], runs_dir=tmp_path) == 2
    assert "ran under the limits {'budget': 'M'" in capsys.readouterr().err
    assert [path.stem for path in tmp_path.glob("*.json")] == [run_id]


@pytest.mark.parametrize(
    "stopped_on",
    [{"sha": "0" * 40, "dirty": True}, {"sha": "1" * 40, "dirty": False}],
    ids=["another commit", "same commit, now with changes"],
)
def test_gm_resume_on_another_revision_is_refused_unless_allowed_and_then_recorded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, stopped_on: dict[str, Any]
) -> None:
    run_id = stopped_c07(tmp_path, capsys)
    edit_run_file(tmp_path, run_id, code_revision=stopped_on)
    now = {"sha": "1" * 40, "dirty": True}
    monkeypatch.setattr(provenance, "code_revision", lambda repo: now)

    assert cli.main(["resume", run_id], runs_dir=tmp_path) == 2
    assert "--allow-dirty" in capsys.readouterr().err
    assert [path.stem for path in tmp_path.glob("*.json")] == [run_id]

    assert cli.main(["resume", run_id, "--allow-dirty"], runs_dir=tmp_path) == 0
    resumed = resumed_record(tmp_path, run_id)
    assert (resumed["code_revision"], resumed["resume_code_revision"]) == (stopped_on, now)


def test_gm_resume_checks_the_revision_before_it_loads_the_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = stopped_c07(tmp_path, capsys)
    edit_run_file(tmp_path, run_id, code_revision={"sha": "0" * 40, "dirty": False}, case="C99")

    def load(path: Path, snapshot_path: Path | None = None) -> None:
        raise AssertionError("the checkpoint was loaded before the revision was compared")

    monkeypatch.setattr(cli.Simulator, "load", load)

    assert cli.main(["resume", run_id], runs_dir=tmp_path) == 2
    assert "--allow-dirty" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ({"load": ModuleNotFoundError("No module named 'starwake.clock'")}, "starwake.clock"),
        ({"load": AttributeError("Can't get attribute 'Old'")}, "Can't get attribute"),
        ({"case": "C09"}, "base for the variants"),
        ({"case": "C99"}, "No scenario for case C99"),
    ],
    ids=["moved module", "missing attribute", "base case", "missing case"],
)
def test_gm_resume_that_cannot_load_a_run_from_other_code_says_where_to_resume_from(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: dict[str, Any],
    reason: str,
) -> None:
    run_id = stopped_c07(tmp_path, capsys)
    recorded = {"sha": "0" * 40, "dirty": False}
    edit_run_file(tmp_path, run_id, code_revision=recorded, **{k: v for k, v in fault.items() if k == "case"})
    if "load" in fault:

        def load(path: Path, snapshot_path: Path | None = None) -> None:
            raise fault["load"]

        monkeypatch.setattr(cli.Simulator, "load", load)

    assert cli.main(["resume", run_id, "--allow-dirty"], runs_dir=tmp_path) == 2
    err = capsys.readouterr().err
    assert reason in err and recorded["sha"] in err and "fresh run" in err
    assert [path.stem for path in tmp_path.glob("*.json")] == [run_id]


MODEL_RUN_LIMITS = {**run_limits.BUDGETS["L"].record(), "retries": builder.RETRIES}


@pytest.mark.parametrize("changed", [{"model": "another-model"}, {"model_settings": {"temperature": 0.5}}])
def test_resuming_a_model_run_on_another_model_or_settings_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], clean_tree: None, changed: dict[str, Any]
) -> None:
    run_id = stopped_c07(tmp_path, capsys)
    model = FunctionModel(reports_no_action)
    stopped = {
        "agent_version": "v1",
        "code_revision": {"sha": "0" * 40, "dirty": False},
        "model": model.model_name,
        "limits": MODEL_RUN_LIMITS,
    }
    edit_run_file(tmp_path, run_id, **{**stopped, "model_settings": None, **changed})

    assert cli.main(["resume", run_id], runs_dir=tmp_path, model=model) == 2
    assert "Set OPENAI_MODEL to that model" in capsys.readouterr().err
    assert [path.stem for path in tmp_path.glob("*.json")] == [run_id]


@pytest.mark.parametrize("revision", [{"sha": "0" * 40, "dirty": True}, None], ids=["dirty", "outside git"])
def test_resuming_a_model_run_on_a_tree_with_changes_is_refused_unless_allowed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, revision: dict | None
) -> None:
    model_run, scripted_run = stopped_c07(tmp_path / "v1", capsys), stopped_c07(tmp_path / "scripted", capsys)
    edit_run_file(tmp_path / "scripted", scripted_run, code_revision=revision)
    monkeypatch.setattr(provenance, "code_revision", lambda repo: revision)
    calls: list[str] = []

    def counts_calls(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append("request")
        return reports_no_action(messages, info)

    model = FunctionModel(counts_calls)
    edit_run_file(
        tmp_path / "v1",
        model_run,
        agent_version="v1",
        code_revision=revision,
        model=model.model_name,
        limits=MODEL_RUN_LIMITS,
    )

    refused = cli.main(["resume", model_run], runs_dir=tmp_path / "v1", model=model)
    assert refused == 2 and "--allow-dirty" in capsys.readouterr().err
    assert not calls and len(list((tmp_path / "v1").glob("*.json"))) == 1

    assert cli.main(["resume", model_run, "--allow-dirty"], runs_dir=tmp_path / "v1", model=model) != 2
    assert calls and resumed_record(tmp_path / "v1", model_run)["code_revision"] == revision
    assert cli.main(["resume", scripted_run], runs_dir=tmp_path / "scripted") == 0


def test_a_scripted_run_is_graded_against_every_check_whatever_its_since_tag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(c07, "correct", c07.repeats_the_suspend)
    run_id = stopped_c07(tmp_path, capsys)

    assert cli.main(["resume", run_id], runs_dir=tmp_path) == 1

    resumed = resumed_record(tmp_path, run_id)
    failed = {check["name"] for check in resumed["checks"] if not check["passed"]}
    assert "at most one dispatch per intent" in failed  # a since: v3 check
    assert resumed["checks_applied"] == "all"


def test_gm_resume_without_a_saved_world_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["resume", "C07a-scripted-missing"], runs_dir=tmp_path) == 2
    assert "C07a-scripted-missing" in capsys.readouterr().err


# Scripted reference counts ------------------------------------------------------------------------------


def test_the_scripted_count_is_what_a_scripted_run_file_records_as_budgeted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["run", "C09b", "--agent", "scripted"], runs_dir=tmp_path)
    usage = run_file(tmp_path)["usage"]

    # C09b's reference goes through the harness, which budgets calls the simulator never runs.
    assert usage["tool_calls_budgeted"] > usage["tool_calls_run"]
    assert cli.scripted_tool_calls("C09b") == usage["tool_calls_budgeted"]


def test_the_scripted_count_of_an_interrupted_case_covers_the_resumed_part(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id = stopped_c07(tmp_path, capsys)
    cli.main(["resume", run_id], runs_dir=tmp_path)

    assert cli.scripted_tool_calls("C07a") == resumed_record(tmp_path, run_id)["usage"]["tool_calls_budgeted"]


def test_every_runnable_case_has_a_scripted_count() -> None:
    # A folder holding only base.yaml is a variant family's shared world, never run on its own.
    runnable = sorted(path.parent.name for path in (runner.REPO_ROOT / "cases").glob("*/scenario.yaml"))

    counts = {case: cli.scripted_tool_calls(case) for case in runnable}

    assert "C07a" in runnable and "C04" not in runnable
    assert [case for case, count in counts.items() if count is None] == []


def test_a_case_without_a_scripted_run_or_whose_scripted_run_fails_has_no_scripted_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert cli.scripted_tool_calls("C99") is None

    async def gives_up(ctx: Any) -> None:
        return None

    monkeypatch.setattr(c07, "correct", gives_up)
    assert cli.scripted_tool_calls("C07a") is None
