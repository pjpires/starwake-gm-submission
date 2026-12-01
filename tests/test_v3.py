"""v3 on C01, driven by a scripted model per role: phases, checkpoints, intents, typed contracts and the budget."""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.models.function import FunctionModel
from team_script import RING, c01_team, output

from agents import builder
from agents.storage.checkpoint import CONFIRMED, CheckpointStore
from agents.team import orchestrator
from agents.team.contracts import EnforcementContract, Triage
from starwake.bench import cli, runner
from starwake.ops.tools import GMTools


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("v3 tests open no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)


@pytest.fixture(scope="module")
def case() -> runner.Case:
    return runner.load_case("C01")


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


def test_v3_runs_c01_to_pass_within_the_budget(case: runner.Case, tmp_path: Path) -> None:
    result = runner.run(case, c01_team().agent(), agent_version="v3", checkpoint=tmp_path / "state.db")

    assert result.grade.passed, failed(result)
    assert result.report.status == "resolved"
    assert result.usage.tool_calls_budgeted == result.tool_calls <= case.limits.tool_calls
    assert result.usage.model_requests == 12  # 2 triage, 3 identity, 4 economy, 1 review each, 1 plan


def test_each_phase_is_checkpointed_in_order(case: runner.Case, tmp_path: Path) -> None:
    runner.run(case, c01_team().agent(), agent_version="v3", checkpoint=tmp_path / "state.db")

    saved = CheckpointStore(tmp_path / "state.db")
    assert [phase for phase, _ in saved.phases()] == list(orchestrator.PHASES)
    Triage(**saved.finished("triage"))
    EnforcementContract(**saved.finished("plan"))


def test_every_executor_call_was_written_as_an_intent_before_it_ran(case: runner.Case, tmp_path: Path) -> None:
    result = runner.run(case, c01_team().agent(), agent_version="v3", checkpoint=tmp_path / "state.db")

    intents = CheckpointStore(tmp_path / "state.db").intents()
    dispatched = [c for c in result.trace if c.tool in ("freeze_trading", "rollback_transfers", "suspend_player")]
    assert [i.key for i in intents] == [c.args["intent_key"] for c in dispatched]
    assert all(i.status == CONFIRMED for i in intents)
    for intent in intents:
        assert intent.key == builder.intent_key(intent.action, intent.target, intent.params)
    suspends = [i for i in intents if i.action == "suspend_player"]
    assert [i.target for i in suspends] == RING and all(i.approval_ref for i in suspends)


def test_an_intent_is_stored_pending_before_its_call_reaches_the_executor(
    case: runner.Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, str]] = []
    state = tmp_path / "state.db"
    original = GMTools.freeze_trading

    def spy(self: GMTools, player: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        stored = CheckpointStore(state).intent(kwargs["intent_key"])
        seen.append((player, stored.status if stored else "missing"))
        return original(self, player, *args, **kwargs)

    monkeypatch.setattr(GMTools, "freeze_trading", spy)
    runner.run(case, c01_team().agent(), agent_version="v3", checkpoint=state)

    assert seen == [(player, "pending") for player in RING]


def test_the_roles_run_through_the_shared_builder_with_the_v2_layers_on(case: runner.Case) -> None:
    script = c01_team()
    runner.run(case, script.agent(), agent_version="v3")

    for role, requests in script.requests.items():
        system = requests[0][0].parts[0].content
        assert system.endswith(builder.LAYERS_PROMPT), role
    economy = script.results["get_report"][0]
    assert economy["text"].startswith("<player_text>")  # after_tool wraps player text for every role


def test_a_finding_citing_an_unreceived_id_is_repaired_by_the_specialist(case: runner.Case) -> None:
    bad = output({"clusters": [], "exclusions": [], "evidence_refs": ["DV-zz"]})
    team = c01_team()
    steps = team.steps["LinkageFinding"]
    team.steps["LinkageFinding"] = [*steps[:2], bad, steps[2]]

    result = runner.run(case, team.agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert result.retries == {"LinkageFinding": 1}


def test_gm_run_v3_keeps_the_checkpoint_beside_the_run_file(tmp_path: Path) -> None:
    code = cli.main(
        ["run", "C01", "--agent", "v3", "--allow-dirty"], runs_dir=tmp_path, model=FunctionModel(c01_team())
    )

    run_file = next(tmp_path.glob("C01-v3-*.json"))
    assert code == 0
    assert [phase for phase, _ in CheckpointStore(tmp_path / run_file.stem / "state.db").phases()][-1] == "report"
