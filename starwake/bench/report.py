"""`gm report <run files or dirs>`: one Markdown summary of a set of runs, for comparing milestones and versions.

Runs of several agent versions share one report only when they share code, model and settings, and per case the same
scenario and checks. Core pass counts `since: v1` checks only; later-version checks are listed as capability coverage.
Runs on one shared memory file are checked in run order: each must start from the store the previous run left, which
is how C11 shows day 1's writes survived.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from agents.pii import EMAIL, IPV4
from starwake.bench import provenance, runner

# Every run in one report must agree on these, or its rows would not be comparable.
SHARED = ("model", "model_settings", "code_revision")
PER_CASE = ("scenario_hash", "base_scenario_hash", "initial_state_hash", "checks_hash")
RUN_TIME = re.compile(r"-(\d{8}T\d{6}\d*Z)-")  # the UTC start stamp in a run id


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
    *,
    scripted_calls: Callable[[str], int | None] = lambda case: None,
) -> str:
    """`scripted_calls` gives a case's scripted reference count on this code, or None for "scripted n/a"."""
    records = final_runs(runs)
    if not records:
        raise Mixed("no run files given")
    for key in SHARED:
        values = {json.dumps(record.get(key), sort_keys=True) for record in records}
        if len(values) > 1:
            raise Mixed(f"the runs differ in {key} ({', '.join(sorted(values))}); report each set separately")
    # Without since tags every check reads as core; that holds only for v1, which has no later-version checks.
    if untagged := [r for r in records if r["agent_version"] != "v1" and any("since" not in c for c in r["checks"])]:
        raise Mixed(f"{len(untagged)} non-v1 run(s) predate since tags on checks; rerun them")
    if moved := [record for record in records if record.get("resume_code_revision")]:
        raise Mixed(f"{len(moved)} run(s) resumed on other code than they started on; report them separately")
    inputs: dict[str, set[str]] = defaultdict(set)
    for record in records:
        inputs[record["case"]].add(json.dumps([record.get(key) for key in PER_CASE]))
    stores: dict[tuple[str, str], set[str]] = defaultdict(set)
    for record in records:  # memory off, fresh per run, or one file's store: each a different agent setup
        stores[(record["case"], record["agent_version"])].add((record.get("memory") or {}).get("store", "off"))
    if mixed := sorted(f"{case} {version}" for (case, version), seen in stores.items() if len(seen) > 1):
        raise Mixed(f"the runs of {', '.join(mixed)} differ in memory store; report each set separately")
    if differ := sorted(case for case, seen in inputs.items() if len(seen) > 1):
        raise Mixed(
            f"the scenario, start state or checks differ across the runs of {', '.join(differ)}; "
            "report each set separately"
        )
    first = records[0]
    revision = first["code_revision"] or {}
    here = provenance.code_revision(runner.REPO_ROOT) or {}
    versions = sorted({record["agent_version"] for record in records}, key=str)
    by_case: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_case[(record["case"], record["agent_version"])].append(record)

    lines = [
        f"# {title}",
        "",
        f"Agent {', '.join(f'`{v}`' for v in versions)}, "
        f"model `{first['model']}`{settings_text(first['model_settings'])}, "
        f"code `{revision.get('sha', 'unknown')[:7]}`{' (dirty)' if revision.get('dirty') else ''}. "
        "Cost is estimated at list prices; a resumed run counts once, with its stopped part included. "
        "Core counts `since: v1` checks only. "
        f"Scripted is the scripted agent's budgeted tool calls, rerun on code `{here.get('sha', 'unknown')[:7]}`.",
        "",
        "| Case | Agent | Budget | Pass | Core | Budgeted tool calls, median (range) / limit, scripted "
        "| Input tokens, median | Cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    details = []
    total_cost: float | None = 0.0
    coverage: dict[tuple[str, str, str], list[bool]] = defaultdict(list)
    scripted = {case: scripted_calls(case) for case in sorted({case for case, _ in by_case})}  # once per case
    for case, version in sorted(by_case, key=str):
        group = by_case[(case, version)]
        tool_calls = [record["usage"]["tool_calls_budgeted"] for record in group]  # refused calls count too
        costs = [estimated_cost(record["model"], record["usage"]) for record in group]
        cost = None if None in costs else sum(costs)
        total_cost = None if cost is None or total_cost is None else total_cost + cost
        passed = sum(record["verdict"] == "PASS" for record in group)
        lines.append(
            f"| {case} {slug(case, cases_root)} | {version} | {group[0]['limits']['budget']} | {passed}/{len(group)} "
            f"| {sum(map(core_passed, group))}/{len(group)} "
            f"| {statistics.median(tool_calls):g} ({min(tool_calls)}–{max(tool_calls)}) / "
            f"{group[0]['limits']['tool_calls']}, scripted {'n/a' if scripted[case] is None else scripted[case]} "
            f"| {statistics.median(record['usage']['input_tokens'] for record in group):,.0f} "
            f"| {'unknown' if cost is None else f'${cost:.3f}'} |"
        )
        details += failures(case if len(versions) == 1 else f"{case} {version}", group)
        for record in group:
            for check in record["checks"]:
                if check.get("since", "v1") != "v1":
                    coverage[(case, version, check["name"])].append(check["passed"])
    cost_text = "cost unknown" if total_cost is None else f"${total_cost:.2f} estimated"
    ran = {case: sorted({v for c, v in by_case if c == case}, key=str) for case, _ in by_case}
    # A case only some versions ran would tilt their totals, so the totals cover the cases every version ran.
    totals = []
    for version in versions:
        mine = [record for record in records if record["agent_version"] == version and ran[record["case"]] == versions]
        passed = sum(record["verdict"] == "PASS" for record in mine)
        core = f", {sum(map(core_passed, mine))}/{len(mine)} on core checks" if len(versions) > 1 else ""
        totals.append(f"{f'{version}: ' if len(versions) > 1 else ''}{passed}/{len(mine)} runs pass{core}")
    if len(versions) == 1:
        lines += ["", f"**{'; '.join(totals)}; {cost_text}.**"]
    else:
        lines += ["", f"**On the cases every version ran, {'; '.join(totals)}. All runs: {cost_text}.**"]
        if left := [f"{c} only in {', '.join(vs)}" for c, vs in sorted(ran.items()) if vs != versions]:
            lines += ["", f"Left out of those totals: {'; '.join(left)}."]
    if coverage:
        lines += ["", "## Capability coverage", "", "| Case | Agent | Check | Passed |", "|---|---|---|---|"]
        lines += [f"| {c} | {v} | {name} | {sum(r)}/{len(r)} |" for (c, v, name), r in sorted(coverage.items())]
    if exposure := pii_exposure(by_case):
        lines += [
            "",
            "## Personal data sent to the model",
            "",
            "Distinct raw emails and IPs in each run's model messages; v2 masks them before the model sees them.",
            "",
            "| Case | Agent | Per run |",
            "|---|---|---|",
        ]
        lines += [f"| {c} | {v} | {', '.join(map(str, counts))} |" for (c, v), counts in exposure]
    if carried := memory_carryover(runs):
        lines += [
            "",
            "## Memory carried between runs",
            "",
            "| Store | Earlier run | Earlier run wrote | Later run | Carried |",
        ]
        lines += ["|---|---|---|---|---|", *carried]
    if details:
        lines += ["", "## Failed checks", "", "Each check with the runs it failed in and one run's detail.", ""]
        lines += details
    return "\n".join(lines) + "\n"


def memory_carryover(runs: dict[str, dict[str, Any]]) -> list[str]:
    """A row per consecutive pair of runs on one memory file: did the later start from what the earlier wrote?

    A stopped run and its resumption are both in the chain, so every part's writes are accounted for.
    """
    chains: dict[str, list[tuple[str, str, dict[str, Any]]]] = defaultdict(list)
    for run_id, run in runs.items():
        memory, stamp = run.get("memory") or {}, RUN_TIME.search(run_id)
        if memory.get("store") not in (None, "off", "fresh") and stamp:
            chains[memory["store"]].append((stamp.group(1), run_id, memory))
    rows = []
    for store, chain in sorted(chains.items()):
        chain.sort()
        for (_, earlier, left), (_, later, found) in zip(chain, chain[1:], strict=False):
            wrote = left["after"] != left["before"]
            if found["before"] != left["after"]:
                carried = "**no: the store changed between the runs**"
            else:
                carried = "yes" if wrote else "nothing to carry"
            rows.append(f"| `{store}` | {earlier} | {'yes' if wrote else 'no'} | {later} | {carried} |")
    return rows


def core_passed(record: dict[str, Any]) -> bool:
    """Every core check passed and the run raised no error."""
    return not record["error"] and all(c["passed"] for c in record["checks"] if c.get("since", "v1") == "v1")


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


def pii_exposure(by_case: dict[tuple[str, str], list[dict[str, Any]]]) -> list[tuple[tuple[str, str], list[int]]]:
    """Per case and version, the distinct raw emails and IPs each run's model requests carried; empty if none did."""
    rows = []
    for key in sorted(by_case, key=str):
        counts = []
        for record in by_case[key]:
            messages = record.get("messages", [])
            # What the model was sent: every request, and the replies replayed in later requests' history.
            last_request = max((i for i, m in enumerate(messages) if m.get("kind") == "request"), default=-1)
            text = "\n".join(_strings(messages[: last_request + 1]))
            counts.append(len(set(EMAIL.findall(text)) | set(IPV4.findall(text))))
        rows.append((key, counts))
    return rows if any(any(counts) for _, counts in rows) else []


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for item in value.values() for s in _strings(item)]
    if isinstance(value, list):
        return [s for item in value for s in _strings(item)]
    return []
