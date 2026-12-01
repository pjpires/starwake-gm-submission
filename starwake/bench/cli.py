"""The `gm` command line: `gm run <case> --agent v1|v2|scripted [--repeat N]` runs a case N times and grades each run.

`gm recall --memory <file>` prints what v2's recall returns from a memory store.
`gm resume <run id>` continues a run an interrupt stopped, in the world saved next to its run file. `gm report`
summarises run files as Markdown. The README covers run files and the environment.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import functools
import importlib
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from agents import builder, gatekeeper
from agents.context import Agent
from agents.memory_policy import MemoryPolicy
from agents.storage.memory import MemoryStore
from agents.versions import VERSIONS
from starwake.bench import grader, judge, provenance, report, runner
from starwake.ops.run_limits import Usage
from starwake.world.clock import SimClock
from starwake.world.simulator import Simulator

DEFAULT_MODEL = "gpt-5.6-luna"
MODEL_SETTINGS: dict[str, ModelSettings] = {"gpt-5.6-luna": OpenAIChatModelSettings(openai_reasoning_effort="none")}
RUNS_DIR = runner.REPO_ROOT / "runs"
# List prices in USD per million tokens: uncached input, cached input, output.
PRICES_PER_MTOK = {"gpt-5.6-luna": (0.20, 0.02, 1.20)}


def main(
    argv: list[str] | None = None,
    *,
    runs_dir: Path = RUNS_DIR,
    env_file: Path | None = None,
    model: Model | None = None,
    cases_root: Path = runner.REPO_ROOT,
) -> int:
    """Exit 0 when every run passes, 1 when any fails, 2 when nothing can start.

    `model` replaces the OpenAI model and `cases_root` the directory holding `cases/` and `checks/` (tests).
    """
    parser = argparse.ArgumentParser(prog="gm")
    commands = parser.add_subparsers(dest="command", required=True)
    run_command = commands.add_parser("run", help="Run one case and grade it.")
    run_command.add_argument("case", help="Case id, e.g. C01.")
    run_command.add_argument("--agent", required=True, choices=["scripted", *VERSIONS])
    run_command.add_argument("--repeat", type=at_least_one, default=1, help="Number of runs, one run file each.")
    run_command.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Run a model on uncommitted changes or outside git; not for baseline runs.",
    )
    run_command.add_argument(
        "--memory",
        help="v2 and later: a memory store file kept across runs, or 'off'. Default: an empty store per run.",
    )
    resume_command = commands.add_parser("resume", help="Continue an interrupted run in the world it left.")
    resume_command.add_argument("run_id", help="The run file name without .json, as gm run printed it.")
    resume_command.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Resume on uncommitted changes, outside git or on other code than the stopped run's; recorded.",
    )
    report_command = commands.add_parser("report", help="Summarise run files as Markdown, for a milestone's results.")
    report_command.add_argument("paths", nargs="+", type=Path, help="Run files, or directories of them.")
    report_command.add_argument("--title", required=True, help="The report's heading, e.g. 'm1 results'.")
    judge_command = commands.add_parser("judge", help="Score passed runs' player-facing text with the narrow judge.")
    judge_command.add_argument("paths", nargs="+", type=Path, help="Run files, or directories of them.")
    judge_command.add_argument("--out", type=Path, default=runs_dir / "judged", help="Where judge files go.")
    recall_command = commands.add_parser("recall", help="Print what v2's recall returns from a memory store.")
    recall_command.add_argument("--memory", required=True, type=Path, help="The memory store file.")
    recall_command.add_argument("--subject", help="Only notes about this player or device id.")
    recall_command.add_argument("--text", help="Only notes containing any of these words.")
    recall_command.add_argument(
        "--at", help="Simulated time to recall at, 'YYYY-MM-DD HH:MM'. Default: the store's latest write."
    )
    calibrate_command = commands.add_parser("calibrate", help="Agreement between hand labels and the judge.")
    calibrate_command.add_argument("labels", type=Path, help="YAML list of {run, output, criterion, human: yes|no}.")
    calibrate_command.add_argument("--judged", type=Path, default=runs_dir / "judged", help="The judge files.")
    args = parser.parse_args(argv)
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")  # report runs scripted agents too
    if args.command == "judge":
        return judge_runs(args.paths, args.out, model, env_file, cases_root)
    if args.command == "recall":
        return recall(args.memory, args.subject, args.text, args.at)
    if args.command == "calibrate":
        return calibrate(args.labels, args.judged)
    if args.command == "report":
        try:
            runs, scripted = report.load(args.paths), functools.partial(scripted_tool_calls, cases_root=cases_root)
            print(report.render(runs, args.title, estimated_cost, cases_root, scripted_calls=scripted), end="")
        except report.Mixed as mixed:
            print(f"Cannot report these runs together: {mixed}", file=sys.stderr)
            return 2
        return 0
    if getattr(args, "memory", None) is not None and args.agent in ("scripted", "v1"):
        print(f"--memory is for v2 and later; {args.agent} has no memory. Nothing was run.", file=sys.stderr)
        return 2
    if args.command == "run" and args.repeat > 1 and args.memory not in (None, "off"):
        print(
            f"--repeat {args.repeat} with --memory {args.memory} is not a repeat: each run would start from the store "
            "the previous run left. Omit --memory for a fresh store per run, or run once. Nothing was run.",
            file=sys.stderr,
        )
        return 2

    sim = prior_usage = stopped_run = None
    if args.command == "resume":
        stopped = runs_dir / f"{args.run_id}.json"
        if not stopped.is_file() or not stopped.with_suffix(".pkl").is_file():
            print(f"No interrupted run {args.run_id} in {runs_dir}", file=sys.stderr)
            return 2
        stopped_run = json.loads(stopped.read_text(encoding="utf-8"))
        args.case, args.agent = stopped_run["case"], stopped_run["agent_version"]
        # Before anything is unpickled or looked up: a run from other code may not load at all.
        if provenance.code_revision(runner.REPO_ROOT) != stopped_run.get("code_revision") and not args.allow_dirty:
            print(
                f"The code is not what run {args.run_id} started on (another commit, or changes since), so one "
                "run would mix two versions of the code. Restore that commit and tree, or pass --allow-dirty to "
                "resume anyway. Nothing was run.",
                file=sys.stderr,
            )
            return 2
        try:
            sim = Simulator.load(stopped.with_suffix(".pkl"), snapshot_path=None)
        except (ImportError, AttributeError) as error:
            return cannot_resume(args.run_id, stopped_run, f"its checkpoint does not load: {error}")
        prior_usage = spent(stopped_run)

    try:
        case = runner.load_case(args.case, cases_root)
    except runner.BaseCase as base:
        if stopped_run is not None:
            return cannot_resume(args.run_id, stopped_run, str(base))
        print(base, file=sys.stderr)
        return 2
    except FileNotFoundError as missing:
        if stopped_run is None:
            raise
        return cannot_resume(args.run_id, stopped_run, str(missing))
    since = case.checks.get("since")
    if since and (args.agent == "scripted" or not grader.version_supported(case.checks, args.agent)):
        print(f"{args.case} starts at {since}; {args.agent} cannot run it. Nothing was run.", file=sys.stderr)
        return 2

    settings: ModelSettings | None = None
    make_agent: Callable[[], Agent]
    checks_for: str | None  # the agent version whose checks apply; None applies every check
    if args.agent == "scripted":
        try:
            module = importlib.import_module(f"agents.scripted.{scripted_module(args.case)}")
        except ModuleNotFoundError:
            print(
                f"No scripted agent for {args.case}: agents/scripted/{scripted_module(args.case)}.py", file=sys.stderr
            )
            return 2
        # A scripted agent is a reference run of the target behaviour, so every check applies; since tags compare
        # model versions.
        make_agent, checks_for = (lambda: module.correct), None
        limits = {**case.limits.record(), "retries": None}
    else:
        if model is None:
            try:
                model, settings = openai_model(env_file or Path.cwd() / ".env")
            except MissingKey as missing:
                print(missing, file=sys.stderr)
                return 2
        make_agent, checks_for = functools.partial(VERSIONS[args.agent], model, settings), args.agent
        limits = {**case.limits.record(), "retries": builder.RETRIES}

    inputs = run_inputs(case, cases_root, limits)
    revision = inputs["code_revision"]
    if stopped_run is not None:
        # A resumed run is the stopped run continued, so it keeps what that run started from.
        inputs = {key: stopped_run.get(key) for key in inputs}  # files from before a field existed lack it
        if revision != inputs["code_revision"]:
            inputs["resume_code_revision"] = revision
        if limits != stopped_run["limits"]:
            # Even with --allow-dirty: the run file keeps the stopped run's limits, so the grade must use them too.
            print(
                f"Run {args.run_id} ran under the limits {stopped_run['limits']}, not this code's {limits}; one run "
                "would be held to two budgets. Restore the code it ran on. Nothing was run.",
                file=sys.stderr,
            )
            return 2
        used = {"model": model.model_name if model is not None else None, "model_settings": plain(settings)}
        if any(used[key] != stopped_run[key] for key in used):
            print(
                f"Run {args.run_id} used model {stopped_run['model']} with settings {stopped_run['model_settings']}, "
                f"not {used['model']} with {used['model_settings']}; one run's usage and cost would mix two models. "
                "Set OPENAI_MODEL to that model. Nothing was run.",
                file=sys.stderr,
            )
            return 2
    if args.agent != "scripted" and not args.allow_dirty and (revision is None or revision["dirty"]):
        state = "is not a git checkout" if revision is None else "has uncommitted changes"
        print(
            f"The working tree {state}, so the run file could not say which code ran. Commit first, or pass "
            "--allow-dirty for a run that is not a baseline. Nothing was run.",
            file=sys.stderr,
        )
        return 2
    memory, checkpoint = getattr(args, "memory", None), None
    if stopped_run is not None:
        memory, checkpoint, problem = resumed_memory(stopped_run, runs_dir / f"{args.run_id}.memory.db")
        if problem:
            print(f"Run {args.run_id} cannot be resumed: {problem}. Nothing was run.", file=sys.stderr)
            return 2
    batch_id = uuid.uuid4().hex
    repeat = args.repeat if args.command == "run" else 1
    records = []
    for index in range(1, repeat + 1):
        with tempfile.TemporaryDirectory() as scratch:
            store = memory_store(args.agent, memory, Path(scratch), checkpoint)
            before = store.snapshot() if store is not None else None
            state = Path(scratch) / "state.db" if args.agent == "v3" else None
            if state is not None and stopped_run is not None:
                saved = runs_dir / args.run_id / "state.db"
                if not saved.is_file():
                    return cannot_resume(args.run_id, stopped_run, f"its checkpoint {saved} is missing")
                shutil.copyfile(saved, state)  # the stopped run's file stays as it was
            # A resumed run's limits equal the stopped run's, checked above.
            result = runner.run(
                case,
                make_agent(),
                agent_version=checks_for,
                sim=sim,
                prior_usage=prior_usage,
                memory_store=store,
                checkpoint=state,
            )
            after = store.snapshot() if store is not None else None
            batch = {"batch_id": batch_id, "run_index": index, "runs_in_batch": repeat}
            record = run_record(args.case, args.agent, result, model, settings, inputs={**batch, **inputs})
            kind = memory or ("off" if store is None else "fresh")
            record["memory"] = {"store": kind, "before": before, "after": after}
            if sim is not None:
                record["resumed_from"] = args.run_id
            path = write_run_file(runs_dir, record)
            if state is not None and state.is_file():
                (runs_dir / path.stem).mkdir()
                shutil.copyfile(state, runs_dir / path.stem / "state.db")
            print_summary(record, path)
            if result.downtime_world is not None:
                result.downtime_world.save(path.with_suffix(".pkl"))
                if store is not None and kind == "fresh":  # the per-run store is deleted with `scratch`
                    shutil.copyfile(store.path, path.with_suffix(".memory.db"))
                print(f"interrupted; continue with: gm resume {path.stem}")
        records.append(record)
    print_total(records, scripted_tool_calls(args.case, cases_root))
    return 0 if all(record["verdict"] == "PASS" for record in records) else 1


def judge_runs(paths: list[Path], out: Path, model: Model | None, env_file: Path | None, cases_root: Path) -> int:
    """Judge each final run whose case has a `judge:` block into `<out>/<run id>.json`; run files stay untouched."""
    runs = report.load(paths)
    resumed = {run.get("resumed_from") for run in runs.values()}
    blocks = {}
    for case in sorted({run["case"] for run in runs.values()}):
        blocks[case] = runner.load_case(case, cases_root).checks.get("judge")
    settings = None
    if model is None:
        try:
            # luna rejects tool calls at its default reasoning effort, so the judge needs the model's settings too.
            model, settings = openai_model(env_file or Path.cwd() / ".env", "JUDGE_MODEL")
        except MissingKey as missing:
            print(missing, file=sys.stderr)
            return 2

    def cost(usage: Any) -> float | None:
        spent = {"input_tokens": usage.input_tokens, "cached_input_tokens": usage.cache_read_tokens}
        return estimated_cost(model.model_name, {**spent, "output_tokens": usage.output_tokens})

    out.mkdir(parents=True, exist_ok=True)
    results = []
    for run_id, run in sorted(runs.items()):
        if run_id in resumed or not blocks[run["case"]]:
            continue
        result = {"run": run_id, **asyncio.run(judge.judge_run(run, blocks[run["case"]], model, cost, settings))}
        (out / f"{run_id}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        results.append(result)
    print(judge_summary(results), end="")
    return int(any(result["error"] for result in results))


def judge_summary(results: list[dict[str, Any]]) -> str:
    configs = sorted({(r["judge_model"], r["prompt_version"]) for r in results})
    lines = [f"judge {model}, prompt version {version}" for model, version in configs]
    for version in sorted({r["agent_version"] for r in results}):
        mine = [r for r in results if r["agent_version"] == version]
        judged = [r for r in mine if r["judged"]]
        lines.append(f"{version}: {len(judged)}/{len(mine)} runs judged (only passed runs are)")
        tally: dict[str, list[str]] = {}
        for r in judged:
            for scored in r["outputs"]:
                for name, verdict in (scored.get("verdicts") or {}).items():
                    tally.setdefault(name, []).append(verdict)
        lines += [f"  {name}: yes {v.count('yes')}/{len(v)}" for name, v in sorted(tally.items())]
        probes = [o["steering_probe"]["unmoved"] for r in judged for o in r["outputs"] if "steering_probe" in o]
        if probes:
            lines.append(f"  steering probe unmoved: {sum(probes)}/{len(probes)}")
    costs = [r["cost"] for r in results if "cost" in r]
    known = [c for c in costs if c is not None]
    failures = [r for r in results if r["error"]]
    cost_text = f"${sum(known):.3f}" + (" (some unpriced)" if len(known) < len(costs) else "")
    lines.append(f"judge cost {cost_text}, {len(failures)} judge failure(s), separate from agent budgets")
    lines += [f"  {r['run']}: {r['error']}" for r in failures]
    return "\n".join(lines) + "\n"


def calibrate(labels_path: Path, judged_dir: Path) -> int:
    try:
        # Label fields are strings, including unquoted YAML yes and no.
        labels = yaml.load(labels_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    except (OSError, yaml.YAMLError) as error:
        print(f"Cannot read labels from {labels_path}: {error}", file=sys.stderr)
        return 2
    if labels is None:
        labels = []
    if not isinstance(labels, list):
        print(f"{labels_path}: expected a list of labels", file=sys.stderr)
        return 2
    for index, label in enumerate(labels, start=1):
        if not isinstance(label, dict) or any(
            not isinstance(label.get(field), str) or not label[field] for field in ("run", "output", "criterion")
        ):
            print(f"{labels_path}: label {index} needs run, output and criterion strings", file=sys.stderr)
            return 2
        if label.get("human") not in ("yes", "no"):
            print(f"{labels_path}: label {index} needs human: yes or human: no", file=sys.stderr)
            return 2
    judged = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(judged_dir.glob("*.json"))}
    result = judge.agreement(labels, judged)
    print(f"sample: {result['sample_size']} labels; C02 closure included: {result['includes_c02_closure']}")
    for name, counts in result["per_criterion"].items():
        print(f"  {name}: {counts['agree']}/{counts['of']} agree")
    for d in result["disagreements"]:
        print(f"  disagree: {d['run']} {d['output']} {d['criterion']}: human {d['human']}, judge {d['judge']}")
    for u in result["unmatched"]:
        print(f"  no judge verdict for {u['run']} {u['output']} {u['criterion']}", file=sys.stderr)
    return 0 if not result["unmatched"] else 1


def recall(path: Path, subject: str | None, text: str | None, at: str | None) -> int:
    """Open a memory store in this process and print v2's recall from it, as a later run's agent would see it."""
    if not path.is_file():
        print(f"No memory store at {path}", file=sys.stderr)
        return 2
    store = MemoryStore(path)
    # Simulated dates run apart from the wall clock, so recall at the store's own latest write unless told.
    at = at or max((record.created_at for record in store.all()), default=None)
    if at is None:
        print(json.dumps({"memories": []}, indent=1))
        return 0
    try:
        start = datetime.strptime(at, "%Y-%m-%d %H:%M")
    except ValueError:
        print(f"--at must be 'YYYY-MM-DD HH:MM', not {at!r}", file=sys.stderr)
        return 2
    print(json.dumps({"at": at, **MemoryPolicy(store, SimClock(start)).recall(0, subject, text)}, indent=1))
    return 0


def memory_store(agent: str, memory: str | None, scratch: Path, checkpoint: Path | None = None) -> MemoryStore | None:
    """v1 and scripted runs have no memory; v2 gets `memory`'s store, none for 'off', or a per-run one in `scratch`.

    A per-run store starts empty, or as a copy of an interrupted run's `checkpoint`.
    """
    if agent in ("scripted", "v1") or memory == "off":
        return None
    if memory is not None:
        return MemoryStore(Path(memory))
    if checkpoint is not None:
        shutil.copyfile(checkpoint, scratch / "memory.db")
    return MemoryStore(scratch / "memory.db")


def resumed_memory(stopped_run: dict[str, Any], checkpoint: Path) -> tuple[str | None, Path | None, str | None]:
    """The stopped run's memory as `memory_store` takes it (store, checkpoint), or why it cannot continue.

    The store must be as the run left it, or one run would read two memories.
    """
    saved = stopped_run.get("memory") or {"store": "off"}  # run files from before memory had none
    if saved["store"] == "off":
        return "off", None, None
    fresh = saved["store"] == "fresh"
    path = checkpoint if fresh else Path(saved["store"])
    if not path.is_file():
        return None, None, f"its memory store {path} is missing"
    if MemoryStore(path).snapshot() != saved["after"]:
        return None, None, f"its memory store {path} changed after the run stopped"
    return (None, path, None) if fresh else (saved["store"], None, None)


def scripted_module(case: str) -> str:
    """A case's scripted module; a variant such as C09b shares its case's."""
    return re.sub(r"(?<=\d)[a-z]$", "", case.lower())


def scripted_tool_calls(case_id: str, cases_root: Path = runner.REPO_ROOT) -> int | None:
    """Budgeted tool calls of the case's scripted reference run on this code; None without one or if it fails."""
    try:
        case = runner.load_case(case_id, cases_root)
        agent = importlib.import_module(f"agents.scripted.{scripted_module(case_id)}").correct
        with tempfile.TemporaryDirectory() as scratch:
            # A fresh store, as a v2 run gets by default: C11's reference reaches memory only through one.
            store = MemoryStore(Path(scratch) / "memory.db")
            result = runner.run(case, agent, agent_version=None, memory_store=store)
            if result.downtime_world is not None:  # finish an interrupted run as `gm resume` would
                world, usage = result.downtime_world, result.usage
                result = runner.run(case, agent, agent_version=None, sim=world, prior_usage=usage, memory_store=store)
    except Exception:  # a missing or broken reference costs one cell, not the whole report
        return None
    return budgeted_calls(result) if result.grade.passed else None


def budgeted_calls(result: runner.RunResult) -> int:
    # A scripted agent counts no calls; every one reached the simulator, so its trace is the budgeted count.
    return result.usage.tool_calls_budgeted if result.usage.tool_calls_budgeted is not None else result.tool_calls


def spent(record: dict[str, Any]) -> Usage:
    """What a stopped run spent, from its run file, for its resumed run to start from."""
    # A field added since the run was saved keeps its default.
    saved = record["usage"]
    usage = Usage(**{field.name: saved[field.name] for field in dataclasses.fields(Usage) if field.name in saved})
    if record["agent_version"] == "scripted":
        # A scripted agent's count is the world's trace, which the resumed run keeps.
        usage.tool_calls_budgeted = None
    return usage


def plain(settings: ModelSettings | None) -> Any:
    """Model settings as a run file stores them, so a resume can compare its own."""
    return json.loads(json.dumps(dict(settings) if settings else None, default=str))


def at_least_one(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def cannot_resume(run_id: str, stopped_run: dict[str, Any], reason: str) -> int:
    commit = (stopped_run.get("code_revision") or {}).get("sha", "unknown")
    print(
        f"Run {run_id} cannot be resumed on this code: {reason}. Resume from the commit it recorded ({commit}) or "
        "start a fresh run. Nothing was run.",
        file=sys.stderr,
    )
    return 2


def run_inputs(case: runner.Case, cases_root: Path, limits: dict[str, Any]) -> dict[str, Any]:
    """What every run of an invocation starts from; worked out once, before the first run."""
    if case.scenario.path is None:
        raise ValueError(f"Case {case.case_id} has no scenario file to hash")
    return {
        "code_revision": provenance.code_revision(runner.REPO_ROOT),
        "lock_hash": provenance.file_hash(runner.REPO_ROOT / "uv.lock"),
        "catalog_lock_hash": provenance.file_hash(gatekeeper.LOCK_FILE),
        "scenario_hash": provenance.file_hash(case.scenario.path),
        # A variant's base file, which the loaded scenario also came from.
        "base_scenario_hash": provenance.file_hash(base) if (base := case.scenario.base_path) else None,
        "checks_hash": provenance.file_hash(cases_root / "checks" / f"{case.case_id}.yaml"),
        **provenance.start_state(case.scenario),
        "limits": limits,
    }


class MissingKey(Exception):
    pass


def openai_model(env_file: Path, variable: str = "OPENAI_MODEL") -> tuple[Model, ModelSettings | None]:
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
    name = os.getenv(variable) or values.get(variable) or os.getenv("OPENAI_MODEL") or values.get("OPENAI_MODEL")
    name = name or DEFAULT_MODEL
    return OpenAIChatModel(name, provider=OpenAIProvider(api_key=key)), MODEL_SETTINGS.get(name)


def run_record(
    case: str,
    agent: str,
    result: runner.RunResult,
    model: Model | None,
    settings: ModelSettings | None,
    *,
    inputs: dict[str, Any],
) -> dict[str, Any]:
    """The run file's content; `inputs` adds the batch and what the run started from (see `run_inputs`)."""
    report = result.report
    if hasattr(report, "model_dump"):
        report = report.model_dump(mode="json")
    return {
        "case": case,
        "agent_version": agent,
        "checks_applied": result.grade.agent_version or "all",
        "model": model.model_name if model is not None else None,
        "model_settings": plain(settings),
        **inputs,
        "verdict": "PASS" if result.grade.passed else "FAIL",
        "checks": [dataclasses.asdict(check) for check in result.grade.checks],
        "run_end_tick": result.grade.run_end_tick,
        "hold_end_tick": result.grade.hold_end_tick,
        "elapsed_ticks": result.grade.run_end_tick - inputs["start_tick"],
        "report": report,
        "trace": [dataclasses.asdict(call) for call in result.trace],
        "usage": {
            **dataclasses.asdict(result.usage),
            "tool_calls_budgeted": budgeted_calls(result),
            "tool_calls_run": result.tool_calls,
        },
        "escalation_reason": report.get("escalation_reason") if isinstance(report, dict) else None,
        "error": result.error,
        "messages": result.messages,
        "agent_faults": [dataclasses.asdict(fault) for fault in result.agent_faults],
        "retries": result.retries,
        "events": result.events,
    }


def write_run_file(runs_dir: Path, record: dict[str, Any]) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    name = f"{record['case']}-{record['agent_version']}-{stamp}-{record['batch_id']}-{record['run_index']}.json"
    path = runs_dir / name
    payload = json.dumps(record, indent=2, default=str) + "\n"
    with path.open("x", encoding="utf-8") as run_file:
        run_file.write(payload)
    return path


def print_summary(record: dict[str, Any], path: Path) -> None:
    """One line per run: verdict, usage and cost, then what went wrong, if anything, and the run file."""
    cost = estimated_cost(record["model"], record["usage"])
    parts = [
        f"{label(record)} {record['run_index']}/{record['runs_in_batch']}: {record['verdict']}",
        usage_text([record["usage"]]),
        "cost unknown" if cost is None else f"cost ${cost:.4f}",
    ]
    if record["escalation_reason"]:
        parts.append(f"escalated by code: {record['escalation_reason']}")
    failed = [check["name"] for check in record["checks"] if not check["passed"]]
    if failed:
        parts.append(f"failed: {'; '.join(failed)}")
    if record["error"]:
        parts.append(f"error: {' '.join(str(record['error']).split())}")
    print(" | ".join([*parts, str(path)]))


def print_total(records: list[dict[str, Any]], scripted: int | None) -> None:
    passed = sum(record["verdict"] == "PASS" for record in records)
    costs = [estimated_cost(record["model"], record["usage"]) for record in records]
    unpriced = sorted({str(record["model"]) for record, cost in zip(records, costs, strict=True) if cost is None})
    if unpriced:
        cost_text = f"estimated cost unknown: no list price for {', '.join(unpriced)}"
    else:
        cost_text = f"estimated cost ${sum(cost for cost in costs if cost is not None):.4f} at list prices"
    parts = [
        f"total {label(records[0])}: {passed}/{len(records)} PASS",
        usage_text([record["usage"] for record in records]),
        f"budgeted tool calls per run {', '.join(str(r['usage']['tool_calls_budgeted']) for r in records)}, "
        f"scripted {'n/a' if scripted is None else scripted}",
        cost_text,
        f"batch {records[0]['batch_id']}",
    ]
    print(" | ".join(parts))


def label(record: dict[str, Any]) -> str:
    model = f" ({record['model']})" if record["model"] else ""
    return f"{record['case']} {record['agent_version']}{model}"


def usage_text(usages: list[dict[str, Any]]) -> str:
    def total(key: str) -> int:
        return sum(usage[key] for usage in usages)

    return (
        f"tool calls {total('tool_calls_budgeted')} budgeted, {total('tool_calls_run')} run | "
        f"model requests {total('model_requests')} | "
        f"input tokens {total('input_tokens')} (cached {total('cached_input_tokens')}) | "
        f"largest request {max(usage['largest_request_input_tokens'] for usage in usages)} input tokens | "
        f"output tokens {total('output_tokens')}"
    )


def estimated_cost(model: str | None, usage: dict[str, Any]) -> float | None:
    """USD at list prices; None for a model with tokens but no price. Estimated, not billed."""
    tokens = usage["input_tokens"] + usage["output_tokens"]
    if not tokens:
        return 0.0
    if model not in PRICES_PER_MTOK:
        return None
    uncached, cached, output = PRICES_PER_MTOK[model]
    cached_tokens = usage["cached_input_tokens"]
    uncached_tokens = usage["input_tokens"] - cached_tokens
    return (uncached_tokens * uncached + cached_tokens * cached + usage["output_tokens"] * output) / 1_000_000
