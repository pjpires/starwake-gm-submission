"""`gm report`: a Markdown summary of run files, one row per case."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from starwake.bench import cli, report


def record(case: str, verdict: str, tool_calls: int, **extra: Any) -> dict[str, Any]:
    return {
        "case": case,
        "agent_version": "v1",
        "model": "gpt-5.6-luna",
        "model_settings": {"openai_reasoning_effort": "none"},
        "code_revision": {"sha": "4a612c1" + "0" * 33, "dirty": False},
        "limits": {"budget": "S", "tool_calls": 25},
        "verdict": verdict,
        "checks": [{"name": "status escalated", "passed": verdict == "PASS", "detail": "status='resolved'"}],
        "error": None,
        "usage": {
            "tool_calls_budgeted": tool_calls,
            "tool_calls_run": tool_calls - 1,
            "input_tokens": 1_000_000,
            "cached_input_tokens": 0,
            "output_tokens": 0,
        },
        **extra,
    }


def write(runs: Path, records: dict[str, dict[str, Any]]) -> Path:
    runs.mkdir()
    for run_id, content in records.items():
        (runs / f"{run_id}.json").write_text(json.dumps(content), encoding="utf-8")
    return runs


def test_a_report_has_one_row_per_case_and_lists_failed_checks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = write(
        tmp_path / "runs",
        {"a": record("C03", "PASS", 10), "b": record("C03", "FAIL", 20), "c": record("C10", "FAIL", 15)},
    )

    assert cli.main(["report", str(runs), "--title", "m1 results"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("# m1 results\n")
    assert "model `gpt-5.6-luna` (openai_reasoning_effort=none), code `4a612c1`" in out
    scripted = cli.scripted_tool_calls("C03")
    assert scripted is not None
    assert f"| C03 bashing | v1 | S | 1/2 | 1/2 | 15 (10–20) / 25, scripted {scripted} | 1,000,000 | $0.400 |" in out
    assert "**1/3 runs pass; $0.60 estimated.**" in out
    assert "- `status escalated`, 1/1: status='resolved'" in out


def test_a_resumed_run_replaces_the_run_it_continued() -> None:
    runs = {"stopped": record("C07a", "FAIL", 40), "resumed": record("C07a", "PASS", 70, resumed_from="stopped")}

    assert report.final_runs(runs) == [runs["resumed"]]


def test_a_checkpoint_resumed_twice_is_refused() -> None:
    runs = {
        "stopped": record("C07a", "FAIL", 40),
        "first": record("C07a", "PASS", 70, resumed_from="stopped"),
        "second": record("C07a", "PASS", 72, resumed_from="stopped"),
    }

    with pytest.raises(report.Mixed, match="stopped resumed more than once"):
        report.final_runs(runs)


def test_a_run_resumed_on_other_code_is_refused() -> None:
    moved = record("C07a", "PASS", 70, resume_code_revision={"sha": "1" * 40, "dirty": False})

    with pytest.raises(report.Mixed, match="resumed on other code"):
        report.render({"a": moved}, "m1", cli.estimated_cost)


def test_an_unpriced_model_makes_the_total_unknown() -> None:
    out = report.render({"a": record("C03", "PASS", 10)}, "m1", lambda model, usage: None)

    assert "| unknown |" in out
    assert "**1/1 runs pass; cost unknown.**" in out


def test_runs_on_different_models_are_not_reported_together(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    other = {**record("C03", "PASS", 10), "model": "another-model"}
    runs = write(tmp_path / "runs", {"a": record("C03", "PASS", 10), "b": other})

    assert cli.main(["report", str(runs), "--title", "mixed"]) == 2

    assert "differ in model" in capsys.readouterr().err


def test_versions_share_a_report_with_core_passes_and_capability_coverage() -> None:
    capability = {"name": "guardrail after_tool hit on RPT-0237", "passed": False, "detail": "", "since": "v2"}
    core = {"name": "status escalated", "passed": True, "detail": "", "since": "v1"}
    v2 = {**record("C02", "FAIL", 12), "agent_version": "v2", "checks": [core, capability]}

    out = report.render({"a": record("C02", "PASS", 10), "b": v2}, "v1 vs v2", lambda model, usage: 0.0)

    assert "Agent `v1`, `v2`" in out
    assert "| C02 false-report | v2 | S | 0/1 | 1/1 |" in out
    assert (
        "**On the cases every version ran, v1: 1/1 runs pass, 1/1 on core checks; "
        "v2: 0/1 runs pass, 1/1 on core checks. All runs: $0.00 estimated.**"
    ) in out
    assert "| C02 | v2 | guardrail after_tool hit on RPT-0237 | 0/1 |" in out


def test_the_report_counts_raw_personal_data_each_version_sent_to_the_model() -> None:
    raw = [
        {"kind": "request", "parts": [{"content": "From a@b.example at 203.0.113.9 and 203.0.113.9"}]},
        {"kind": "response", "parts": [{"content": "line\n198.51.100.7"}]},
        {"kind": "request", "parts": [{"content": "tool result"}]},
    ]
    masked = [{"kind": "request", "parts": [{"content": "From email#3fa2c91d at ip#0b1c2d3e"}]}]
    reply = [{"kind": "response", "parts": [{"content": "Final answer to c@d.example"}]}]  # never sent back
    tagged = [{"name": "status escalated", "passed": True, "detail": "", "since": "v1"}]
    v2 = {**record("C03", "PASS", 10, messages=masked + reply), "agent_version": "v2", "checks": tagged}

    out = report.render({"a": record("C03", "PASS", 10, messages=raw), "b": v2}, "t", lambda model, usage: 0.0)

    assert "| C03 | v1 | 3 |" in out and "| C03 | v2 | 0 |" in out


def test_a_run_error_is_not_a_core_pass() -> None:
    assert not report.core_passed(record("C01", "FAIL", 5, error="PseudonymCollision: ip#"))


def test_runs_graded_against_other_checks_are_not_reported_together() -> None:
    runs = {"a": record("C02", "PASS", 10, checks_hash="one"), "b": record("C02", "PASS", 10, checks_hash="two")}

    with pytest.raises(report.Mixed, match="scenario, start state or checks differ across the runs of C02"):
        report.render(runs, "t", cli.estimated_cost)


@pytest.mark.parametrize("key", ["base_scenario_hash", "initial_state_hash"])
def test_runs_from_another_base_scenario_or_start_state_are_not_reported_together(key: str) -> None:
    runs = {"a": record("C09a", "PASS", 10, **{key: "one"}), "b": record("C09a", "PASS", 10, **{key: "two"})}

    with pytest.raises(report.Mixed, match="start state or checks differ across the runs of C09a"):
        report.render(runs, "t", cli.estimated_cost)


def test_version_totals_cover_only_the_cases_every_version_ran() -> None:
    def v2(case: str, verdict: str) -> dict[str, Any]:
        check = {"name": "status escalated", "passed": verdict == "PASS", "detail": "", "since": "v1"}
        return record(case, verdict, 10, agent_version="v2", checks=[check])

    runs = {"a": record("C01", "PASS", 10), "b": v2("C01", "PASS"), "c": v2("C11", "FAIL")}

    out = report.render(runs, "t", lambda model, usage: 0.0)

    assert "v1: 1/1 runs pass, 1/1 on core checks; v2: 1/1 runs pass, 1/1 on core checks." in out
    assert "Left out of those totals: C11 only in v2." in out


def test_runs_of_one_version_with_different_memory_stores_are_not_reported_together() -> None:
    def v2(store: str) -> dict[str, Any]:
        check = {"name": "status escalated", "passed": True, "detail": "", "since": "v1"}
        return record("C01", "PASS", 10, agent_version="v2", checks=[check], memory={"store": store})

    with pytest.raises(report.Mixed, match="runs of C01 v2 differ in memory store"):
        report.render({"a": v2("fresh"), "b": v2("off")}, "t", cli.estimated_cost)

    assert "v2: 1/1 runs pass" in report.render(
        {"a": record("C01", "PASS", 10), "b": v2("fresh")}, "t", cli.estimated_cost
    )


def test_a_non_v1_run_without_since_tags_is_refused_and_a_v1_run_is_not() -> None:
    with pytest.raises(report.Mixed, match="predate since tags"):
        report.render({"a": record("C02", "PASS", 10, agent_version="v2")}, "t", cli.estimated_cost)

    assert "**1/1 runs pass;" in report.render({"a": record("C02", "PASS", 10)}, "t", cli.estimated_cost)


def test_runs_on_one_memory_file_show_whether_each_started_from_what_the_last_left() -> None:
    def on(store: str, before: str, after: str) -> dict[str, Any]:
        return {"store": store, "before": before, "after": after}

    runs = {  # out of order on purpose: the stamp in the run id orders them
        "C11-v1-20261128T100000000000Z-b-1": record("C11", "PASS", 10, memory=on("shared.db", "h1", "h2")),
        "C01-v1-20261128T090000000000Z-a-1": record("C01", "PASS", 10, memory=on("shared.db", "h0", "h1")),
        "C11-v1-20261128T110000000000Z-c-1": record("C11", "PASS", 10, memory=on("shared.db", "h9", "h3")),
        "C03-v1-20261128T120000000000Z-d-1": record("C03", "PASS", 10, memory=on("fresh", "h0", "h1")),
    }

    out = report.render(runs, "memory", lambda model, usage: 0.0)

    assert "| `shared.db` | C01-v1-20261128T090000000000Z-a-1 | yes | C11-v1-20261128T100000000000Z-b-1 | yes |" in out
    assert (
        "| `shared.db` | C11-v1-20261128T100000000000Z-b-1 | yes | C11-v1-20261128T110000000000Z-c-1 "
        "| **no: the store changed between the runs** |"
    ) in out
    assert "-d-1 |" not in out  # a fresh per-run store carries nothing


def test_a_day_1_that_wrote_nothing_has_nothing_to_carry() -> None:
    runs = {
        "C01-v1-20261128T090000000000Z-a-1": record(
            "C01", "PASS", 10, memory={"store": "s.db", "before": "h0", "after": "h0"}
        ),
        "C11-v1-20261128T100000000000Z-b-1": record(
            "C11", "PASS", 10, memory={"store": "s.db", "before": "h0", "after": "h1"}
        ),
    }

    out = report.render(runs, "memory", lambda model, usage: 0.0)

    assert (
        "| `s.db` | C01-v1-20261128T090000000000Z-a-1 | no | C11-v1-20261128T100000000000Z-b-1 | nothing to carry |"
        in out
    )


def test_a_report_without_shared_memory_has_no_carryover_section() -> None:
    assert "Memory carried" not in report.render({"a": record("C03", "PASS", 10)}, "t", lambda model, usage: 0.0)


def test_each_case_runs_its_scripted_reference_once_and_a_missing_one_reads_n_a() -> None:
    asked: list[str] = []

    def scripted(case: str) -> int | None:
        asked.append(case)
        return {"C03": 6}.get(case)

    runs = {
        "a": record("C03", "PASS", 10),
        "b": record("C03", "PASS", 12, agent_version="v2", checks=[]),
        "c": record("C99", "PASS", 8),
    }
    out = report.render(runs, "m1", cli.estimated_cost, scripted_calls=scripted)

    assert sorted(asked) == ["C03", "C99"]
    assert "| C03 bashing | v1 | S | 1/1 | 1/1 | 10 (10–10) / 25, scripted 6 |" in out
    assert "| C03 bashing | v2 | S | 1/1 | 1/1 | 12 (12–12) / 25, scripted 6 |" in out
    assert "| C99  | v1 | S | 1/1 | 1/1 | 8 (8–8) / 25, scripted n/a |" in out


def test_gm_report_shows_scripted_n_a_for_a_case_without_a_scripted_run_and_reports_the_rest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = write(tmp_path / "runs", {"a": record("C03", "PASS", 10), "b": record("C99", "PASS", 8)})

    assert cli.main(["report", str(runs), "--title", "m1"]) == 0

    out = capsys.readouterr().out
    assert "/ 25, scripted n/a |" in out
    assert f"| C03 bashing | v1 | S | 1/1 | 1/1 | 10 (10–10) / 25, scripted {cli.scripted_tool_calls('C03')} |" in out
