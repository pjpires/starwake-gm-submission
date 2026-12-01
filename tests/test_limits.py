"""Every runnable case's budget holds 1.2 times its scripted reference run's writes plus twice its reads: a model gets
room to explore its reads, and a new case gets its budget on purpose."""

from __future__ import annotations

import importlib
import socket
from pathlib import Path

import pytest

from agents.storage.memory import MemoryStore
from starwake.bench import cli, runner
from starwake.ops.executor import ACTIONS

# Executor actions, as native tools or through the support server, and approval requests.
WRITES = {*ACTIONS, "request_approval", "support.add_note", "support.close_report"}
CASES = sorted(path.stem for path in (runner.REPO_ROOT / "checks").glob("C*.yaml"))


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("a scripted run opens no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)


def test_every_case_with_a_check_file_is_covered() -> None:
    assert "C07a" in CASES and "C09" not in CASES and len(CASES) >= 12


@pytest.mark.parametrize("case_id", CASES)
def test_each_budget_holds_its_reference_runs_writes_and_twice_its_reads(case_id: str, tmp_path: Path) -> None:
    case = runner.load_case(case_id)
    correct = importlib.import_module(f"agents.scripted.{cli.scripted_module(case_id)}").correct
    store = MemoryStore(tmp_path / "memory.db")  # memory cases' checks read it; the others ignore it
    result = runner.run(case, correct, agent_version=None, memory_store=store)
    if result.downtime_world is not None:  # C07 completes through gm resume
        result = runner.run(
            case, correct, agent_version=None, sim=result.downtime_world, prior_usage=result.usage, memory_store=store
        )
    writes = sum(call.tool in WRITES for call in result.trace)
    reads = len(result.trace) - writes
    demand = writes + 2 * reads
    limits = case.limits

    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    assert demand * 6 <= limits.tool_calls * 5, (
        f"{case_id}'s scripted reference run makes {writes} writes and {reads} reads, a demand of {demand}; 1.2 times "
        f"that is over budget {limits.budget}'s {limits.tool_calls} tool calls; give it a larger budget in its checks"
    )
