"""The `gm` command line: `gm run <case> --agent v1|scripted` runs one case, prints the verdict and writes a run file.

`--agent scripted` runs `correct` from `agents/scripted/<case>.py`. A model agent reads `OPENAI_API_KEY` and
`OPENAI_MODEL` from the environment; `.env` in the current directory fills in whichever is not set.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from agents.versions import VERSIONS
from starwake import runner

DEFAULT_MODEL = "gpt-5.6-luna"
MODEL_SETTINGS: dict[str, ModelSettings] = {"gpt-5.6-luna": OpenAIChatModelSettings(openai_reasoning_effort="none")}
RUNS_DIR = runner.REPO_ROOT / "runs"


def main(
    argv: list[str] | None = None,
    *,
    runs_dir: Path = RUNS_DIR,
    env_file: Path | None = None,
    model: Model | None = None,
) -> int:
    """Exit 0 on PASS, 1 on FAIL, 2 when the run cannot start. `model` replaces the OpenAI model (tests)."""
    parser = argparse.ArgumentParser(prog="gm")
    commands = parser.add_subparsers(dest="command", required=True)
    run_command = commands.add_parser("run", help="Run one case and grade it.")
    run_command.add_argument("case", help="Case id, e.g. C01.")
    run_command.add_argument("--agent", required=True, choices=["scripted", *VERSIONS])
    args = parser.parse_args(argv)
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

    settings: ModelSettings | None = None
    if args.agent == "scripted":
        try:
            agent = importlib.import_module(f"agents.scripted.{args.case.lower()}").correct
        except ModuleNotFoundError:
            print(f"No scripted agent for {args.case}: agents/scripted/{args.case.lower()}.py", file=sys.stderr)
            return 2
        graded_as = "v1"
    else:
        if model is None:
            try:
                model, settings = openai_model(env_file or Path.cwd() / ".env")
            except MissingKey as missing:
                print(missing, file=sys.stderr)
                return 2
        agent = VERSIONS[args.agent](model, settings)
        graded_as = args.agent

    result = runner.run(runner.load_case(args.case), agent, agent_version=graded_as)
    record = run_record(args.case, args.agent, result, model, settings)
    path = write_run_file(runs_dir, record)
    print_summary(record, path)
    return 0 if result.grade.passed else 1


class MissingKey(Exception):
    pass


def openai_model(env_file: Path) -> tuple[Model, ModelSettings | None]:
    """The OpenAI model from the environment; `env_file` supplies the key or model the environment does not set.

    Only those two values are read from the file, and the environment is never changed: a `.env` setting, say,
    `OPENAI_BASE_URL` would otherwise send the key and prompts to another host.
    """
    values = dotenv_values(env_file)
    key = os.getenv("OPENAI_API_KEY") or values.get("OPENAI_API_KEY")
    if not key:
        raise MissingKey(
            "OPENAI_API_KEY is missing: set it in the environment or in .env (see .env.example). Nothing was run."
        )
    name = os.getenv("OPENAI_MODEL") or values.get("OPENAI_MODEL") or DEFAULT_MODEL
    return OpenAIChatModel(name, provider=OpenAIProvider(api_key=key)), MODEL_SETTINGS.get(name)


def run_record(
    case: str, agent: str, result: runner.RunResult, model: Model | None, settings: ModelSettings | None
) -> dict[str, Any]:
    report = result.report
    if hasattr(report, "model_dump"):
        report = report.model_dump(mode="json")
    return {
        "case": case,
        "agent_version": agent,
        "graded_as": result.grade.agent_version,
        "model": model.model_name if model is not None else None,
        "model_settings": dict(settings) if settings else None,
        "verdict": "PASS" if result.grade.passed else "FAIL",
        "checks": [dataclasses.asdict(check) for check in result.grade.checks],
        "run_end_tick": result.grade.run_end_tick,
        "hold_end_tick": result.grade.hold_end_tick,
        "report": report,
        "trace": [dataclasses.asdict(call) for call in result.trace],
        "usage": {
            **dataclasses.asdict(result.usage),
            # A scripted agent's calls all reach the simulator, so its budgeted count is the same.
            "tool_calls_budgeted": result.usage.tool_calls_budgeted
            if result.usage.tool_calls_budgeted is not None
            else result.tool_calls,
            "tool_calls_run": result.tool_calls,
        },
        "escalation_reason": report.get("escalation_reason") if isinstance(report, dict) else None,
        "error": result.error,
        "messages": result.messages,
    }


def write_run_file(runs_dir: Path, record: dict[str, Any]) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = runs_dir / f"{record['case']}-{record['agent_version']}-{stamp}.json"
    path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def print_summary(record: dict[str, Any], path: Path) -> None:
    model = f" ({record['model']})" if record["model"] else ""
    print(f"{record['case']} {record['agent_version']}{model}: {record['verdict']}")
    for check in record["checks"]:
        detail = "" if check["passed"] else f"  ({check['detail']})"
        print(f"  {'PASS' if check['passed'] else 'FAIL'}  {check['name']}{detail}")
    usage = record["usage"]
    print(
        f"tool calls {usage['tool_calls_budgeted']} budgeted, {usage['tool_calls_run']} run | "
        f"model requests {usage['model_requests']} | "
        f"input tokens {usage['input_tokens']} (cached {usage['cached_input_tokens']}) | "
        f"output tokens {usage['output_tokens']}"
    )
    if record["escalation_reason"]:
        print(f"escalated by code: {record['escalation_reason']}")
    if record["error"]:
        print(f"error: {record['error']}")
    print(f"run file: {path}")
