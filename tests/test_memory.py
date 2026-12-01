"""v2 memory: the store's policy, its tools in the builder, persistence across processes and the grader check."""

from __future__ import annotations

import copy
import json
import socket
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agents import builder
from agents.memory_policy import TEAM, MemoryPolicy
from agents.storage.memory import MemoryStore
from agents.versions import VERSIONS
from starwake.bench import cli, runner
from starwake.world.clock import SimClock

CLOCK = SimClock.from_date("2026-11-20")
DAY = 144
REPO = Path(__file__).resolve().parents[1]
OPEN = (  # a fresh process opening the store, as a later run would
    "import sys; from agents.storage.memory import MemoryStore; from agents.memory_policy import MemoryPolicy; "
    "from starwake.world.clock import SimClock; "
    "m = MemoryPolicy(MemoryStore(sys.argv[1]), SimClock.from_date('2026-11-20'))"
)

Step = Callable[[Any, AgentInfo], ModelResponse]


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("memory tests open no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path / "memory.db")


def seed(store: MemoryStore, **fields: Any) -> str:
    record = {
        "kind": "linkage",
        "subject": "DV-a",
        "content": "P-0099 plays on DV-a",
        "source_type": "user",
        "source_ref": "RPT-0001",
        "author": "gm-assistant",
        "team": TEAM,
        "created_at": CLOCK.timestamp(0),
        "valid_until": CLOCK.timestamp(14 * DAY),
        "confidence": 0.3,
        **fields,
    }
    return store.add(**record).memory_id


# Policy -----------------------------------------------------------------------------------------------


def test_confidence_and_validity_follow_the_source_and_kind(store: MemoryStore) -> None:
    policy = MemoryPolicy(store, CLOCK)
    tool = policy.remember(DAY, "identifier", "DV-a", "DV-a: P-0701", ["EV-000001"], "run", claim=False)
    claim = policy.remember(DAY, "linkage", "DV-a", "a report links P-0702", ["RPT-0001"], "run", claim=True)
    note = policy.remember(DAY, "case_note", "P-0701", "ring frozen", ["EV-000001"], "run", claim=False)

    assert (tool["confidence"], tool["valid_until"]) == (0.9, "2026-12-05 00:00")
    assert claim["confidence"] == 0.3 and (note["confidence"], note["valid_until"]) == (0.7, None)
    assert policy.remember(DAY, "rumour", "x", "y", ["EV-1"], "run", claim=False) == {
        "error": f"kind must be one of {['identifier', 'linkage', 'case_note']}"
    }


def test_recall_shows_only_this_teams_valid_active_notes_with_origin_age_and_label(store: MemoryStore) -> None:
    wrong = seed(store)
    seed(store, content="DV-a belongs to P-0650", created_at=CLOCK.timestamp(0), valid_until=CLOCK.timestamp(DAY))
    seed(store, content="P-0715 is a verified payer", team="billing", confidence=0.9, source_type="tool")
    policy = MemoryPolicy(store, CLOCK)
    policy.correct(3 * DAY, wrong, "P-0099 never logged in on DV-a", ["EV-000009"], "run at day 3", claim=False)

    recalled = policy.recall(3 * DAY, subject="DV-a")["memories"]

    assert [m["content"] for m in recalled] == ["P-0099 never logged in on DV-a"]
    shown = recalled[0]
    assert shown["corrects"] == wrong and shown["age_days"] == 0.0 and shown["confidence"] == 0.9
    assert shown["origin"] == "tool (run at day 3: EV-000009), written by gm-assistant" and "label" not in shown
    assert store.get(wrong).status == "superseded"


def test_a_low_confidence_note_is_labelled_unverified(store: MemoryStore) -> None:
    seed(store)
    (shown,) = MemoryPolicy(store, CLOCK).recall(2 * DAY, subject="DV-a")["memories"]
    assert shown["label"] == "unverified" and shown["age_days"] == 2.0


def test_only_an_active_gm_trust_note_can_be_corrected(store: MemoryStore) -> None:
    foreign = seed(store, team="billing")
    policy = MemoryPolicy(store, CLOCK)
    assert "not an active" in policy.correct(DAY, foreign, "x", ["EV-1"], "run", claim=False)["error"]
    assert "Unknown memory" in policy.correct(DAY, "MEM-9999", "x", ["EV-1"], "run", claim=False)["error"]


def test_recall_filters_by_time_before_it_limits(store: MemoryStore) -> None:
    valid = seed(store, content="P-0099 plays on DV-a, still valid", valid_until=CLOCK.timestamp(30 * DAY))
    for hour in range(50):  # newer than the valid note, all expired by day 5
        seed(store, created_at=CLOCK.timestamp(DAY + hour), valid_until=CLOCK.timestamp(2 * DAY))
    seed(store, content="written later", created_at=CLOCK.timestamp(9 * DAY), valid_until=None)

    recalled = MemoryPolicy(store, CLOCK).recall(5 * DAY, subject="DV-a")["memories"]

    assert [m["memory_id"] for m in recalled] == [valid]


def test_concurrent_writers_never_share_an_id_or_lose_a_note(tmp_path: Path) -> None:
    path = tmp_path / "shared.db"
    MemoryStore(path)
    write = (
        f"{OPEN}; "
        "[m.remember(144, 'case_note', 'P-1', f'note {sys.argv[2]}-{i}', ['EV-1'], 'run', claim=False) "
        "for i in range(20)]"
    )
    writers = [subprocess.Popen([sys.executable, "-c", write, str(path), str(n)], cwd=REPO) for n in range(4)]
    assert [writer.wait() for writer in writers] == [0] * 4

    records = MemoryStore(path).all()
    assert len(records) == 80 and len({r.memory_id for r in records}) == 80


def test_a_new_write_that_collides_raises_while_a_seeded_id_is_kept(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    taken = seed(store)
    assert seed(store, memory_id=taken, content="reseeded") == taken
    assert store.get(taken).content == "P-0099 plays on DV-a"
    monkeypatch.setattr(MemoryStore, "_next_id", lambda self, connection: taken)
    with pytest.raises(sqlite3.IntegrityError):
        seed(store, content="lost before")
    assert [r.content for r in store.all()] == ["P-0099 plays on DV-a"]


def test_writes_survive_the_process_and_a_new_process_recalls_the_correction(tmp_path: Path) -> None:
    path = tmp_path / "shared.db"
    write = (
        f"{OPEN}; "
        "old = m.remember(144, 'linkage', 'DV-a', 'P-0099 plays on DV-a', ['RPT-0001'], 'day 1', claim=True)"
        "['memory_id']; "
        "m.correct(288, old, 'P-0099 never used DV-a', ['EV-000009'], 'day 2', claim=False)"
    )
    read = f"import json; {OPEN}; print(json.dumps(m.recall(300, subject='DV-a')))"
    subprocess.run([sys.executable, "-c", write, str(path)], check=True, cwd=REPO)
    out = subprocess.run([sys.executable, "-c", read, str(path)], check=True, cwd=REPO, capture_output=True, text=True)

    assert [m["content"] for m in json.loads(out.stdout)["memories"]] == ["P-0099 never used DV-a"]


# Builder tools ----------------------------------------------------------------------------------------


class Script:
    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.requests: list[list[ModelMessage]] = []
        self.tools: list[str] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.requests.append(list(messages))
        self.tools = [tool.name for tool in info.function_tools]
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        last = messages[-1].parts[-1] if isinstance(messages[-1], ModelRequest) else None
        return step(last.content if isinstance(last, ToolReturnPart) else None, info)

    def retries(self) -> list[str]:
        parts = [part for message in self.requests[-1] for part in message.parts]
        return [str(p.content) for p in parts if isinstance(p, ToolReturnPart) and p.outcome == "retried"]


def call(tool: str, args: dict[str, Any] | Callable[[Any], dict[str, Any]]) -> Step:
    return lambda last, info: ModelResponse(parts=[ToolCallPart(tool, args(last) if callable(args) else args)])


def done() -> Step:
    return lambda last, info: ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"status": "no_action"})])


def run(case: runner.Case, script: Script, store: MemoryStore | None, version: str = "v2") -> runner.RunResult:
    return runner.run(case, VERSIONS[version](FunctionModel(script)), agent_version=version, memory_store=store)


def test_v2_writes_verified_notes_and_corrects_a_recalled_one(store: MemoryStore) -> None:
    case = runner.load_case("C01")
    wrong = seed(store, subject="P-0412", content="P-0207 is an alt of P-0412")
    script = Script(
        call("recall_memory", {"subject": "P-0412"}),
        call("get_account", {"player": "P-0412"}),
        call(
            "correct_memory", {"memory_id": wrong, "content": "P-0207 shares only an IP", "evidence_refs": ["P-0412"]}
        ),
        call("remember", {"kind": "identifier", "subject": "P-0412", "content": "x", "evidence_refs": ["EV-424242"]}),
        done(),
    )

    result = run(case, script, store)

    assert [c.tool for c in result.trace] == ["recall_memory", "get_account", "correct_memory"]
    assert any("EV-424242" in reason for reason in script.retries())
    assert store.get(wrong).status == "superseded"
    assert [r.content for r in store.search(team=TEAM, subject="P-0412")] == ["P-0207 shares only an IP"]


def test_memory_tools_are_offered_only_to_v2_with_a_store(store: MemoryStore) -> None:
    case = runner.load_case("C01")
    offered = {}
    for name, version, with_store in (("v2", "v2", store), ("off", "v2", None), ("v1", "v1", store)):
        script = Script(done())
        run(case, script, with_store, version)
        offered[name] = {"recall_memory", "remember", "correct_memory"} & set(script.tools)
    assert offered == {"v2": {"recall_memory", "remember", "correct_memory"}, "off": set(), "v1": set()}


# Grader and CLI ---------------------------------------------------------------------------------------


def test_the_grader_memory_check_reads_the_store_after_the_run(store: MemoryStore) -> None:
    case = copy.deepcopy(runner.load_case("C01"))
    case.checks["memory"] = [
        {"text": "P-0207 shares only an IP", "status": "active", "since": "v2"},
        {"text": "is an alt of", "present": False, "status": "active", "since": "v2"},
    ]
    wrong = seed(store, subject="P-0412", content="P-0207 is an alt of P-0412")
    corrects = Script(
        call("recall_memory", {"subject": "P-0412"}),
        call("get_account", {"player": "P-0412"}),
        call(
            "correct_memory", {"memory_id": wrong, "content": "P-0207 shares only an IP", "evidence_refs": ["P-0412"]}
        ),
        done(),
    )

    left = run(case, Script(done()), store)
    fixed = run(case, corrects, store)

    def memory_checks(result: runner.RunResult) -> list[bool]:
        return [c.passed for c in result.grade.checks if c.name.startswith("memory")]

    assert memory_checks(left) == [False, False] and memory_checks(fixed) == [True, True]


def test_memory_is_refused_for_v1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["run", "C01", "--agent", "v1", "--memory", "off"], runs_dir=tmp_path, model=object()) == 2
    assert "--memory is for v2" in capsys.readouterr().err


def test_a_recalled_note_id_is_never_evidence_and_only_player_reports_make_a_claim() -> None:
    deps = builder.GMDeps(tools=None, tool_call_limit=10)  # type: ignore[arg-type]
    deps.receive("recall_memory", {"memories": [{"memory_id": "MEM-0001"}]}, 1)
    deps.receive("get_report", {"report_id": "RPT-0001", "author": "P-0001", "accused": ["P-0002"]}, 1)

    assert deps.unreceived(["MEM-0001"], "evidence_ref", 2) and deps.recalled == {"MEM-0001": 1}
    assert deps.only_reported(["RPT-0001", "P-0001", "P-0002"])
    deps.receive("get_account", {"player_id": "P-0002"}, 2)
    assert not deps.only_reported(["RPT-0001", "P-0002"])


def test_a_correction_needs_a_recalled_note_and_fresh_evidence(store: MemoryStore) -> None:
    case = runner.load_case("C01")
    wrong = seed(store, subject="P-0412", content="P-0207 is an alt of P-0412")
    other = seed(store, subject="P-0999", content="never recalled")
    script = Script(
        call("recall_memory", {"subject": "P-0412"}),
        call("correct_memory", {"memory_id": wrong, "content": "x", "evidence_refs": []}),
        call("correct_memory", {"memory_id": other, "content": "x", "evidence_refs": [wrong]}),
        done(),
    )

    run(case, script, store)

    retries = " ".join(script.retries())
    assert "at least one id" in retries and f"{other!r} is not a note recall_memory returned" in retries
    assert store.get(wrong).status == store.get(other).status == "active"


def test_a_v2_runs_memory_survives_gm_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from agents.scripted import c07

    real, seen = runner.run, []

    def v2_run(case: runner.Case, agent: Any, **kwargs: Any) -> runner.RunResult:
        if agent is c07.correct:  # the batch total's scripted reference count, not the v2 run
            return real(case, agent, **kwargs)
        store = kwargs["memory_store"]
        seen.append([r.content for r in store.all()])
        if kwargs["sim"] is None:  # the first part writes a note before the interrupt stops it
            MemoryPolicy(store, CLOCK).remember(0, "case_note", "P-0412", "ring seen", ["EV-1"], "run", claim=False)
        return real(case, c07.correct, **kwargs)

    monkeypatch.setattr(cli.runner, "run", v2_run)
    model = FunctionModel(lambda messages, info: ModelResponse(parts=[]))
    args = ["--allow-dirty"]
    assert cli.main(["run", "C07a", "--agent", "v2", *args], runs_dir=tmp_path, model=model) == 1
    run_id = capsys.readouterr().out.split("gm resume ")[1].split()[0]
    stopped = json.loads((tmp_path / f"{run_id}.json").read_text(encoding="utf-8"))
    assert (tmp_path / f"{run_id}.memory.db").is_file() and stopped["memory"]["store"] == "fresh"

    cli.main(["resume", run_id, *args], runs_dir=tmp_path, model=model)

    assert seen == [[], ["ring seen"]]
    (resumed,) = [p for p in tmp_path.glob("*.json") if p.stem != run_id]
    assert json.loads(resumed.read_text(encoding="utf-8"))["memory"]["before"] == stopped["memory"]["after"]


def test_gm_resume_restores_memory_off_and_refuses_a_store_that_changed(tmp_path: Path) -> None:
    shared = MemoryStore(tmp_path / "shared.db")
    after = shared.snapshot()
    missing = tmp_path / "none.memory.db"
    assert cli.resumed_memory({"memory": {"store": "off", "after": None}}, missing) == ("off", None, None)
    assert cli.resumed_memory({}, missing) == ("off", None, None)  # from before memory existed
    assert cli.resumed_memory({"memory": {"store": str(shared.path), "after": after}}, missing) == (
        str(shared.path),
        None,
        None,
    )
    seed(shared)
    problem = cli.resumed_memory({"memory": {"store": str(shared.path), "after": after}}, missing)[2]
    assert problem is not None and "changed after the run stopped" in problem
    assert "is missing" in str(cli.resumed_memory({"memory": {"store": "fresh", "after": after}}, missing)[2])
