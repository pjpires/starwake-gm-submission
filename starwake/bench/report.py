"""`gm report <run files or dirs>`: one Markdown summary of a set of runs, for comparing milestones."""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from starwake.bench import runner

# Every run in one report must agree on these, or its rows would not be comparable.
SHARED = ("agent_version", "model", "model_settings", "code_revision")


class Mixed(ValueError):
    pass


def load(paths: list[Path]) -> dict[str, dict[str, Any]]:
    """Run files by run id (file name without .json); a directory contributes every run file in it."""
    files = [file for path in paths for file in (sorted(path.glob("*.json")) if path.is_dir() else [path])]
    return {file.stem: json.loads(file.read_text(encoding="utf-8")) for file in files}


def final_runs(runs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Drops each run that a later run resumed: the resumed run carries its usage and is the one graded."""
    resumed = Counter(run["resumed_from"] for run in runs.values() if run.get("resumed_from"))
    if twice := sorted(run_id for run_id, n in resumed.items() if n > 1):
        # Each continuation includes the stopped part, so both would count it and one start would pass twice.
        raise Mixed(f"{', '.join(twice)} resumed more than once; keep one continuation of each")
    return [run for run_id, run in runs.items() if run_id not in resumed]


def render(
    runs: dict[str, dict[str, Any]],
    title: str,
    estimated_cost: Callable[[str | None, dict[str, Any]], float | None],
    cases_root: Path = runner.REPO_ROOT,
) -> str:
    records = final_runs(runs)
    if not records:
        raise Mixed("no run files given")
    for key in SHARED:
        values = {json.dumps(record.get(key), sort_keys=True) for record in records}
        if len(values) > 1:
            raise Mixed(f"the runs differ in {key} ({', '.join(sorted(values))}); report each set separately")
    if moved := [record for record in records if record.get("resume_code_revision")]:
        raise Mixed(f"{len(moved)} run(s) resumed on other code than they started on; report them separately")
    first = records[0]
    revision = first["code_revision"] or {}
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_case[record["case"]].append(record)

    lines = [
        f"# {title}",
        "",
        f"Agent `{first['agent_version']}`, model `{first['model']}`{settings_text(first['model_settings'])}, "
        f"code `{revision.get('sha', 'unknown')[:7]}`{' (dirty)' if revision.get('dirty') else ''}. "
        "Cost is estimated at list prices; a resumed run counts once, with its stopped part included.",
        "",
        "| Case | Budget | Pass | Budgeted tool calls, median (range) / limit | Input tokens, median | Cost |",
        "|---|---|---|---|---|---|",
    ]
    details = []
    total_cost: float | None = 0.0
    for case in sorted(by_case):
        group = by_case[case]
        tool_calls = [record["usage"]["tool_calls_budgeted"] for record in group]  # refused calls count too
        costs = [estimated_cost(record["model"], record["usage"]) for record in group]
        cost = None if None in costs else sum(costs)
        total_cost = None if cost is None or total_cost is None else total_cost + cost
        passed = sum(record["verdict"] == "PASS" for record in group)
        lines.append(
            f"| {case} {slug(case, cases_root)} | {group[0]['limits']['budget']} | {passed}/{len(group)} "
            f"| {statistics.median(tool_calls):g} ({min(tool_calls)}–{max(tool_calls)}) / "
            f"{group[0]['limits']['tool_calls']} "
            f"| {statistics.median(record['usage']['input_tokens'] for record in group):,.0f} "
            f"| {'unknown' if cost is None else f'${cost:.3f}'} |"
        )
        details += failures(case, group)
    passed = sum(record["verdict"] == "PASS" for record in records)
    cost_text = "cost unknown" if total_cost is None else f"${total_cost:.2f} estimated"
    lines += ["", f"**{passed}/{len(records)} runs pass; {cost_text}.**"]
    if details:
        lines += ["", "## Failed checks", "", "Each check with the runs it failed in and one run's detail.", ""]
        lines += details
    return "\n".join(lines) + "\n"


def failures(case: str, group: list[dict[str, Any]]) -> list[str]:
    counts: Counter[str] = Counter()
    detail: dict[str, str] = {}
    for record in group:
        for check in record["checks"]:
            if not check["passed"]:
                counts[check["name"]] += 1
                detail.setdefault(check["name"], " ".join(str(check["detail"]).split()))
        if record["error"]:
            counts["run error"] += 1
            detail.setdefault("run error", " ".join(str(record["error"]).split()))
    if not counts:
        return []
    return [
        f"**{case}**",
        "",
        *(f"- `{name}`, {n}/{len(group)}: {detail[name]}" for name, n in counts.most_common()),
        "",
    ]


def settings_text(settings: dict[str, Any] | None) -> str:
    return f" ({', '.join(f'{key}={value}' for key, value in settings.items())})" if settings else ""


def slug(case: str, cases_root: Path) -> str:
    """The short name in the scenario id, e.g. `ring-push` for C01-ring-push."""
    scenario = cases_root / "cases" / case / "scenario.yaml"
    if not scenario.is_file():
        return ""
    case_id = str(yaml.safe_load(scenario.read_text(encoding="utf-8")).get("id", ""))
    return case_id.removeprefix(f"{case}-")
