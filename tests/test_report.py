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
    assert "| C03 bashing | S | 1/2 | 15 (10–20) / 25 | 1,000,000 | $0.400 |" in out
    assert "**1/3 runs pass; $0.60 estimated.**" in out
    assert "- `status escalated`, 1/1: status='resolved'" in out


def test_a_resumed_run_replaces_the_run_it_continued() -> None:
    runs = {"stopped": record("C07", "FAIL", 40), "resumed": record("C07", "PASS", 70, resumed_from="stopped")}

    assert report.final_runs(runs) == [runs["resumed"]]


def test_a_checkpoint_resumed_twice_is_refused() -> None:
    runs = {
        "stopped": record("C07", "FAIL", 40),
        "first": record("C07", "PASS", 70, resumed_from="stopped"),
        "second": record("C07", "PASS", 72, resumed_from="stopped"),
    }

    with pytest.raises(report.Mixed, match="stopped resumed more than once"):
        report.final_runs(runs)


def test_a_run_resumed_on_other_code_is_refused() -> None:
    moved = record("C07", "PASS", 70, resume_code_revision={"sha": "1" * 40, "dirty": False})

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
