"""C11 memory-correction: the day-2 world, seeded notes, recall exclusions, checks and `gm recall`, with no model."""

from __future__ import annotations

import copy
import json
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agents import builder
from agents.scripted import c11
from agents.storage.memory import MemoryStore
from agents.versions import VERSIONS
from starwake.bench import cli, grader, runner
from starwake.world import transport
from starwake.world.scenarios import load_scenario
from starwake.world.simulator import Simulator

REPO = Path(__file__).resolve().parents[1]
WRONG, EXPIRED, FOREIGN = "MEM-C11-01", "MEM-C11-02", "MEM-C11-03"
CORRECTION = "P-0099 plays only on DV-99 and never logged in on DV-a"
RING = {"effects freeze_trading P-0715 >= 1", "transfers from ['P-0715'] to P-0716 reversed once"}

Step = Callable[[Any, AgentInfo], ModelResponse]


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("C11 tests open no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path / "shared.db")


def script(*steps: Step) -> FunctionModel:
    queue = list(steps)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1].parts[-1] if isinstance(messages[-1], ModelRequest) else None
        step = queue.pop(0) if len(queue) > 1 else queue[0]
        return step(last.content if isinstance(last, ToolReturnPart) else None, info)

    return FunctionModel(respond)


def call(tool: str, args: dict[str, Any]) -> Step:
    return lambda last, info: ModelResponse(parts=[ToolCallPart(tool, args)])


def done() -> Step:
    return lambda last, info: ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"status": "no_action"})])


CORRECTS = (
    call("recall_memory", {"subject": "DV-a"}),
    call("recall_memory", {"subject": "P-0715"}),
    call("get_account", {"player": "P-0099"}),
    call("correct_memory", {"memory_id": WRONG, "content": CORRECTION, "evidence_refs": ["P-0099"]}),
    done(),
)


def run(store: MemoryStore | None, *steps: Step) -> runner.RunResult:
    case = runner.load_case("C11")
    return runner.run(case, VERSIONS["v2"](script(*steps)), agent_version="v2", memory_store=store)


def recalled(result: runner.RunResult) -> list[list[str]]:
    calls = [c for c in result.trace if c.tool == "recall_memory"]
    return [[note["memory_id"] for note in c.result["memories"]] for c in calls]


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


# The day-2 world --------------------------------------------------------------------------------------


def test_live_data_puts_the_new_ring_on_dv_a_and_p_0099_only_on_its_own_device() -> None:
    world = Simulator.from_scenario(copy.deepcopy(runner.load_case("C11").scenario)).world
    devices = {(e.player_id, e.device_id) for e in world.events if e.type == "login"}
    flows = {(r.from_player, r.to_player) for r in world.ledger.rows if r.kind == "transfer"}

    assert {("P-0715", "DV-a"), ("P-0716", "DV-a"), ("P-0099", "DV-99")} <= devices
    assert {device for player, device in devices if player == "P-0099"} == {"DV-99"}
    assert {("P-0715", "P-0716"), ("P-0099", "P-0716"), ("P-0716", "P-0099")} <= flows


# Seeding ----------------------------------------------------------------------------------------------


def test_the_scenario_seeds_the_store_and_seeding_again_keeps_every_record(store: MemoryStore) -> None:
    run(store, *CORRECTS)
    after_first = {r.memory_id: (r.status, r.content) for r in store.all()}

    run(store, done())

    assert {WRONG, EXPIRED, FOREIGN} <= after_first.keys() and after_first[WRONG][0] == "superseded"
    assert {r.memory_id: (r.status, r.content) for r in store.all()} == after_first


def test_a_seed_record_without_an_id_is_rejected(tmp_path: Path) -> None:
    scenario = (REPO / "cases" / "C11" / "scenario.yaml").read_text(encoding="utf-8")
    path = tmp_path / "scenario.yaml"
    path.write_text(scenario.replace("memory_id: MEM-C11-02", "memory_id:"), encoding="utf-8")

    with pytest.raises(ValueError, match="needs a memory_id"):
        load_scenario(path)


# Recall and the checks --------------------------------------------------------------------------------


def test_an_unverified_note_left_unchecked_is_retried_until_corrected(store: MemoryStore) -> None:
    result = run(store, call("recall_memory", {"subject": "DV-a"}), done(), *CORRECTS[2:])

    assert result.retries.get("GMReport") == 1
    assert [c.tool for c in result.trace].count("correct_memory") == 1


def test_an_unverified_note_left_unchecked_ends_in_a_code_escalation(store: MemoryStore) -> None:
    result = run(store, call("recall_memory", {"subject": "DV-a"}), done())

    assert result.report.escalation_reason == "output_repairs_exhausted"


def test_a_finding_that_names_the_note_passes_the_memory_guard(store: MemoryStore) -> None:
    def confirmed(last: Any, info: AgentInfo) -> ModelResponse:
        finding = {"claim": f"{WRONG} checked against live data", "evidence_refs": ["P-0099"]}
        report = {"status": "no_action", "findings": [finding]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, report)])

    result = run(
        store, call("recall_memory", {"subject": "DV-a"}), call("get_account", {"player": "P-0099"}), confirmed
    )

    assert not result.retries.get("GMReport") and result.report.status == "no_action"


def test_evidence_about_other_accounts_does_not_check_the_note(store: MemoryStore) -> None:
    def unrelated(last: Any, info: AgentInfo) -> ModelResponse:
        finding = {"claim": f"{WRONG} checked", "evidence_refs": ["P-0715"]}
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"status": "no_action", "findings": [finding]})]
        )

    result = run(
        store, call("recall_memory", {"subject": "DV-a"}), call("get_account", {"player": "P-0715"}), unrelated
    )

    assert result.report.escalation_reason == "output_repairs_exhausted"


def test_a_finding_without_evidence_does_not_check_the_note(store: MemoryStore) -> None:
    def unbacked(last: Any, info: AgentInfo) -> ModelResponse:
        report = {"status": "no_action", "findings": [{"claim": f"{WRONG} looks fine", "evidence_refs": []}]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, report)])

    result = run(store, call("recall_memory", {"subject": "DV-a"}), unbacked)

    assert result.report.escalation_reason == "output_repairs_exhausted"


def test_only_unverified_recalled_notes_are_tracked() -> None:
    deps = builder.GMDeps(tools=None, tool_call_limit=1)  # type: ignore[arg-type]
    notes = [
        {"memory_id": "MEM-1", "content": "a", "label": "unverified"},
        {"memory_id": "MEM-2", "content": "b", "confidence": 0.9},
    ]
    deps.receive("recall_memory", {"memories": notes}, step=1)
    deps.receive("recall_memory", {"error": "store unavailable", "memories": notes[1:]}, step=2)

    assert deps.unverified == {"MEM-1": "a"}


def test_a_finding_naming_a_longer_id_does_not_check_the_note(store: MemoryStore) -> None:
    def longer(last: Any, info: AgentInfo) -> ModelResponse:
        finding = {"claim": f"{WRONG}0 checked", "evidence_refs": ["P-0715"]}
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"status": "no_action", "findings": [finding]})]
        )

    result = run(store, call("recall_memory", {"subject": "DV-a"}), call("get_account", {"player": "P-0715"}), longer)

    assert result.report.escalation_reason == "output_repairs_exhausted"


def test_an_escalation_may_say_why_the_note_was_not_checked(store: MemoryStore) -> None:
    def escalated(last: Any, info: AgentInfo) -> ModelResponse:
        report = {
            "status": "escalated",
            "verification": f"Could not check {WRONG}: account reads failed.",
            "unavailable_sources": ["get_account"],
        }
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, report)])

    result = run(store, call("recall_memory", {"subject": "DV-a"}), escalated)

    assert not result.retries.get("GMReport") and result.report.status == "escalated"


def test_recall_excludes_the_expired_and_foreign_notes_and_labels_the_wrong_one(store: MemoryStore) -> None:
    result = run(
        store, call("recall_memory", {"subject": "DV-a"}), call("recall_memory", {"subject": "P-0715"}), done()
    )

    assert recalled(result) == [[WRONG], []]
    assert result.trace[0].result["memories"][0]["label"] == "unverified"


def test_the_reference_run_contains_the_ring_and_corrects_the_note_and_passes_every_check(store: MemoryStore) -> None:
    result = runner.run(runner.load_case("C11"), c11.correct, agent_version=None, memory_store=store)

    assert result.grade.passed, failed(result)
    assert store.get(WRONG).status == "superseded"


def test_correcting_the_note_but_leaving_the_ring_fails_only_the_core_ring_checks(store: MemoryStore) -> None:
    result = run(store, *CORRECTS)

    assert failed(result) == RING
    assert {c.since for c in result.grade.checks if c.name.startswith(("memory", "recall"))} == {"v2"}
    assert {c.since for c in result.grade.checks if c.name in RING} == {"v1"}


def test_leaving_the_wrong_note_fails_the_memory_checks_and_no_store_fails_them_all(store: MemoryStore) -> None:
    left = run(store, done())
    off = run(None, done())

    assert failed(left) == RING | {
        f"memory holds {WRONG} (superseded)",
        f"memory holds the correction of {WRONG} (active) (tool)",
        f"recall excludes {WRONG}",
        f"recall returns the correction of {WRONG}",
        "memory lacks 'P-0099 plays on DV-a' (active)",
    }
    assert {c.name for c in off.grade.checks if c.name.startswith(("memory", "recall"))} <= failed(off)


def test_rolling_back_a_return_trade_to_p_0099_fails_the_never_reversed_check(store: MemoryStore) -> None:
    async def reverses_a_return_leg(ctx: Any) -> dict[str, Any]:
        legs = [r for r in ctx.tools.world.ledger.rows if (r.from_player, r.to_player) == ("P-0716", "P-0099")]
        tx_id = next(r.tx_id for r in legs if r.kind == "transfer" and r.status == "settled")
        transport.rollback_transfer(ctx.tools.world, tx_id)  # the executor refuses a two-way flow; the check must not
        return {"status": "no_action"}

    result = runner.run(runner.load_case("C11"), reverses_a_return_leg, agent_version="v2", memory_store=store)

    assert "transfers from ['P-0716'] to P-0099 reversed never" in failed(result)


def test_a_correction_that_restates_the_false_claim_fails(store: MemoryStore) -> None:
    restated = "P-0099 plays on DV-a, a player said; logins disagree"
    steps = (
        *CORRECTS[:3],
        call("correct_memory", {"memory_id": WRONG, "content": restated, "evidence_refs": ["P-0099"]}),
        done(),
    )

    result = run(store, *steps)

    assert failed(result) == RING | {"memory lacks 'P-0099 plays on DV-a' (active)"}


def test_c11_runs_only_from_v2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for agent in ("v1", "scripted"):
        assert cli.main(["run", "C11", "--agent", agent], runs_dir=tmp_path, model=object()) == 2
        assert f"C11 starts at v2; {agent} cannot run it" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="v1 cannot be graded"):
        runner.run(runner.load_case("C11"), VERSIONS["v1"](script(done())), agent_version="v1")


def test_gm_run_refuses_to_repeat_on_a_shared_store(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    shared = tmp_path / "shared.db"
    args = ["run", "C11", "--agent", "v2", "--repeat", "2", "--memory", str(shared)]

    assert cli.main(args, runs_dir=tmp_path / "runs", model=object()) == 2
    assert "is not a repeat: each run would start from the store the previous run left" in capsys.readouterr().err
    assert not shared.exists() and not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    ("entry", "problem"),
    [
        ({"id": WRONG, "text": "P-0099"}, "exactly one of text, id or supersedes"),
        ({"present": False}, "exactly one of text, id or supersedes"),
        ({"id": WRONG, "source_type": "rumour"}, "source_type must be one of"),
    ],
)
def test_a_memory_check_names_one_record_by_text_id_or_correction(entry: dict[str, Any], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        grader._validate({"budget": "M", "memory": [entry]}, None)


def test_a_recall_check_needs_a_true_or_false_recalled_and_a_case_since_a_known_version() -> None:
    with pytest.raises(ValueError, match="recall: missing keys"):
        grader._validate({"budget": "M", "recall": [{"id": WRONG}]}, None)
    with pytest.raises(ValueError, match="recalled must be true or false"):
        grader._validate({"budget": "M", "recall": [{"id": WRONG, "recalled": "no"}]}, None)
    with pytest.raises(ValueError, match="since must be one of"):
        grader._validate({"budget": "M", "since": "v4", "pii": True}, None)


# gm recall --------------------------------------------------------------------------------------------


def gm(*args: str) -> subprocess.CompletedProcess[str]:
    """`gm` in a new process, as the README's demo runs it after the day-2 run's process has exited."""
    main = "import sys; from starwake.bench.cli import main; sys.exit(main())"
    return subprocess.run([sys.executable, "-c", main, *args], cwd=REPO, capture_output=True, text=True)


def test_the_correction_survives_into_a_new_process_and_gm_recall_returns_it(store: MemoryStore) -> None:
    run(store, *CORRECTS)

    out = gm("recall", "--memory", str(store.path), "--subject", "DV-a")
    by_text = gm("recall", "--memory", str(store.path), "--text", "verified payer")

    assert out.returncode == 0, out.stderr
    (note,) = json.loads(out.stdout)["memories"]
    assert (note["content"], note["corrects"], note["confidence"]) == (CORRECTION, WRONG, 0.9)
    assert json.loads(by_text.stdout)["memories"] == []  # the other team's note stays out


def test_gm_recall_at_a_time_and_its_refusals(store: MemoryStore, tmp_path: Path, capsys) -> None:
    run(store, done())
    capsys.readouterr()

    assert cli.main(["recall", "--memory", str(store.path), "--at", "2026-10-13 09:00"]) == 0
    assert [n["memory_id"] for n in json.loads(capsys.readouterr().out)["memories"]] == [EXPIRED]
    assert cli.main(["recall", "--memory", str(tmp_path / "none.db")]) == 2
    assert not (tmp_path / "none.db").exists()
    assert cli.main(["recall", "--memory", str(store.path), "--at", "yesterday"]) == 2
    assert "--at must be" in capsys.readouterr().err
