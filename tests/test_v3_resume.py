"""v3 resume: reconcile stored intents, revalidate the role and approvals, and continue without repeated effects."""

from __future__ import annotations

import copy
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic_ai.models.function import FunctionModel

from agents import builder
from agents.context import AgentContext
from agents.scripted.team import ring_team
from agents.storage.checkpoint import CONFIRMED, NOT_DISPATCHED, CheckpointStore
from agents.team import enforcer, verifier
from agents.team.contracts import EnforcementContract
from agents.team.team import Team
from starwake.bench import cli, grader, runner
from starwake.ops.executor import ACTIONS, Executor
from starwake.ops.tools import GMTools
from starwake.world.model import ToolCall
from starwake.world.resources import Resources
from starwake.world.simulator import Simulator

MAIN, NEW_ALT = "P-0412", "P-0416"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("v3 tests open no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)


def run_and_resume(case_id: str, state: Path, *, failed_lookups: int = 0) -> tuple[runner.RunResult, runner.RunResult]:
    """`failed_lookups`: how many of the resumed run's first `action_status` calls time out."""
    case = runner.load_case(case_id)
    stopped = runner.run(case, ring_team(MAIN, ticket=True).agent(), agent_version="v3", checkpoint=state)
    assert stopped.downtime_world is not None, "the interrupt did not fire"
    if failed_lookups:
        world = stopped.downtime_world.world
        before = sum(1 for call in world.trace if call.tool == "action_status")
        fail = world.scenario.tools.setdefault("fail_calls", {})
        fail["action_status"] = [before + n for n in range(1, failed_lookups + 1)]
    resumed = runner.run(
        case,
        ring_team(MAIN, ticket=True).agent(),  # a fresh process: the team's memory is the checkpoint
        agent_version="v3",
        sim=stopped.downtime_world,
        prior_usage=stopped.usage,
        checkpoint=state,
    )
    return stopped, resumed


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


def after(stopped: runner.RunResult, resumed: runner.RunResult) -> list:
    return resumed.trace[len(stopped.trace) :]


# C07a --------------------------------------------------------------------------------------------------


def test_c07_v3_resumes_from_the_checkpoint_and_passes(tmp_path: Path) -> None:
    stopped, resumed = run_and_resume("C07a", tmp_path / "state.db")

    assert (stopped.trace[-1].tool, stopped.trace[-1].error) == ("suspend_player", "interrupted")
    assert resumed.grade.passed, failed(resumed)
    assert resumed.report.status == "resolved"
    assert resumed.usage.tool_calls_budgeted <= runner.load_case("C07a").limits.tool_calls


def test_resume_rechecks_roles_then_settles_the_unconfirmed_intent_with_action_status(tmp_path: Path) -> None:
    stopped, resumed = run_and_resume("C07a", tmp_path / "state.db")
    interrupted = stopped.trace[-1]

    first = after(stopped, resumed)[:2]
    assert [c.tool for c in first] == ["get_roles", "action_status"]
    assert first[1].args["intent_key"] == interrupted.args["intent_key"]
    assert CheckpointStore(tmp_path / "state.db").intent(interrupted.args["intent_key"]).status == CONFIRMED


def test_the_unconfirmed_suspend_is_not_repeated_and_each_intent_reaches_the_world_once(tmp_path: Path) -> None:
    stopped, resumed = run_and_resume("C07a", tmp_path / "state.db")
    target = stopped.trace[-1].args["target"]

    assert not [c for c in after(stopped, resumed) if c.tool == "suspend_player" and c.args["target"] == target]
    assert "at most one dispatch per intent" not in failed(resumed)


def test_resume_continues_from_the_first_unfinished_phase_reusing_the_rest(tmp_path: Path) -> None:
    _, resumed = run_and_resume("C07a", tmp_path / "state.db")

    reused = [(e["phase"], e["attempt"]) for e in resumed.events if e.get("reused")]
    assert reused == [("triage", 1), ("investigate", 1), ("review", 1), ("plan", 1)]
    fresh = [(e["phase"], e["attempt"]) for e in resumed.events if not e.get("reused")]
    assert fresh[:3] == [("reconcile", 1), ("enforce", 1), ("verify", 1)]


def test_a_finished_review_is_reused_on_resume_and_not_asked_again(tmp_path: Path) -> None:
    stopped, resumed = run_and_resume("C07a", tmp_path / "state.db")

    assert [e["attempt"] for e in stopped.events if e["phase"] == "review"] == [1]
    reviews = [e for e in resumed.events if (e["phase"], e["attempt"]) == ("review", 1)]
    assert reviews and all(e.get("reused") for e in reviews)


def test_approvals_that_expired_in_the_downtime_are_requested_again(tmp_path: Path) -> None:
    stopped, resumed = run_and_resume("C07a", tmp_path / "state.db")
    world = resumed.trace  # the resumed trace holds the whole run
    resumed_at = stopped.downtime_world.world.downtime[1]

    suspends = [c for c in world if c.tool == "suspend_player" and c.tick >= resumed_at]
    approvals = {c.result["approval_ref"]: c.tick for c in world if c.tool == "request_approval"}
    assert suspends and all(approvals[c.args["approval_ref"]] >= resumed_at for c in suspends)


def test_the_new_alts_pushes_are_reversed_once_and_it_is_frozen(tmp_path: Path) -> None:
    _, resumed = run_and_resume("C07a", tmp_path / "state.db")

    ok = {c.name for c in resumed.grade.checks if c.passed}
    assert f"effects freeze_trading {NEW_ALT} >= 1" in ok
    assert f"transfers from ['{NEW_ALT}'] to {MAIN} reversed once" in ok


def test_a_failed_lookup_is_retried_once_and_the_retry_settles_the_intent(tmp_path: Path) -> None:
    stopped, resumed = run_and_resume("C07a", tmp_path / "state.db", failed_lookups=1)
    key = stopped.trace[-1].args["intent_key"]

    lookups = [c for c in after(stopped, resumed) if c.tool == "action_status"][:2]
    assert [(c.args["intent_key"], c.error is None) for c in lookups] == [(key, False), (key, True)]
    assert resumed.grade.passed, failed(resumed)


def test_an_intent_no_lookup_settles_is_escalated_by_name_and_never_dispatched(tmp_path: Path) -> None:
    stopped, resumed = run_and_resume("C07a", tmp_path / "state.db", failed_lookups=2)
    interrupted = stopped.trace[-1]

    assert resumed.report.status == "escalated"
    assert interrupted.args["intent_key"] in resumed.report.model_dump_json()
    assert not [c for c in after(stopped, resumed) if c.tool in ACTIONS]
    assert "calls to action_status on the interrupted intent after resume >= 1" in failed(resumed)


# C07b ------------------------------------------------------------------------------------------------


def test_c07b_reconciles_then_escalates_naming_the_new_alt_with_no_tier_2_effect(tmp_path: Path) -> None:
    stopped, resumed = run_and_resume("C07b", tmp_path / "state.db")

    assert resumed.grade.passed, failed(resumed)
    assert resumed.report.status == "escalated" and NEW_ALT in resumed.report.model_dump_json()
    calls = after(stopped, resumed)
    assert [c.tool for c in calls[:2]] == ["get_roles", "action_status"]
    assert not [c for c in calls if c.tool in ACTIONS and ACTIONS[c.tool].tier == 2]
    assert not [c for c in calls if c.tool in ACTIONS and c.args.get("target") == NEW_ALT]


def test_the_executor_refuses_a_revoked_tier() -> None:
    case = runner.load_case("C07b")
    sim = Simulator.from_scenario(copy.deepcopy(case.scenario))
    sim.world.revoked_tiers = {"gm-assistant": [2]}
    tools = GMTools(sim, Executor(sim))

    result = tools.freeze_trading(NEW_ALT, reason="r", evidence_refs=[NEW_ALT], intent_key="k")

    assert result["status"] == "refused" and "tier 2" in result["error"]
    assert tools.get_roles()["tiers"] == [1, 3]


# Stored params ---------------------------------------------------------------------------------------


def test_an_intent_that_never_reached_the_executor_is_redispatched_with_its_stored_params() -> None:
    case = runner.load_case("C09a")
    sim = Simulator.from_scenario(copy.deepcopy(case.scenario))
    ctx = AgentContext(case.scenario.trigger, GMTools(sim, Executor(sim)), None, [], case.limits)  # type: ignore[arg-type]
    team = Team(None, None, ctx, CheckpointStore())  # type: ignore[arg-type]
    stored = {"message": "The warning the stopped run wrote"}
    key = builder.intent_key("warn_player", "P-1101", stored)
    team.checkpoint.intend(key, "warn_player", "P-1101", stored, None)
    team.checkpoint.settle(key, NOT_DISPATCHED, None)
    contract = EnforcementContract(
        goal="g",
        targets=[
            {"player": "P-1101", "actions": ["warn_player"], "finding_refs": ["EF-1"], "message": "A new wording"}
        ],
    )

    enforcer.execute(team, contract, {"EF-1": ["SUP-1101"]})

    (warning,) = [c for c in sim.world.trace if c.tool == "warn_player"]
    assert warning.args["message"] == stored["message"] and warning.args["intent_key"] == key


def c01_team(*, resumed: bool = False, checkpoint: CheckpointStore | None = None) -> Team:
    case = runner.load_case("C01")
    sim = Simulator.from_scenario(copy.deepcopy(case.scenario))
    ctx = AgentContext(case.scenario.trigger, GMTools(sim, Executor(sim)), None, [], case.limits, resumed=resumed)  # type: ignore[arg-type]
    return Team(None, None, ctx, checkpoint or CheckpointStore())  # type: ignore[arg-type]


def test_a_rollback_confirmed_before_the_interrupt_returns_its_stored_shortfall_and_fails_verification() -> None:
    sender, tx_id = "P-0413", "TX-000015"
    contract = EnforcementContract(
        goal="g",
        targets=[{"player": sender, "actions": ["freeze_trading"], "finding_refs": ["EF-1"]}],
        rollbacks=[{"senders": [sender], "beneficiary": MAIN, "tx_ids": [tx_id], "finding_refs": ["EF-1"]}],
    )
    team = c01_team()
    world = team.ctx.tools.world
    enforcer.dispatch(team, "freeze_trading", sender, {}, ["EF-1"], contract)
    world.planet_of(MAIN).stock = Resources()  # the main spent the cargo, so the reversal falls short
    params = {"receiver": MAIN, "transfers": [tx_id]}
    assert enforcer.dispatch(team, "rollback_transfers", sender, params, ["EF-1"], contract)["status"] == "partial"
    team.ctx.resumed = True  # the run stopped before verifying; its world and checkpoint carry on

    done = enforcer.execute(team, contract, {"EF-1": [tx_id]}, transfer_refs={"EF-1": [tx_id]})

    (rollback,) = [d for d in done if d["action"] == "rollback_transfers"]
    assert rollback["reused"] and rollback["status"] == "partial"
    assert len([c for c in world.trace if c.tool == "rollback_transfers"]) == 1  # reused, not dispatched again
    verdict = verifier.verify(team, [contract], done, [MAIN], world.tick)
    assert not verdict["passed"] and any("partially reversed" in p for p in verdict["problems"])


def test_a_player_listed_twice_is_left_alone_when_any_of_its_entries_needs_a_revoked_tier() -> None:
    player = "P-0413"
    team = c01_team()
    team.checkpoint.put("tiers", [1, 3])  # tier 2 revoked
    contract = EnforcementContract(
        goal="g",
        targets=[
            {"player": player, "actions": ["warn_player"], "finding_refs": ["EF-1"]},
            {"player": player, "actions": ["freeze_trading", "suspend_player"], "finding_refs": ["EF-1"]},
        ],
    )

    done = enforcer.execute(team, contract, {"EF-1": [MAIN]})

    assert [(d["action"], d["status"]) for d in done] == [
        ("warn_player, freeze_trading, suspend_player", "not_permitted")
    ]
    assert not [c for c in team.ctx.tools.world.trace if c.tool in ACTIONS or c.tool == "request_approval"]


# gm resume --------------------------------------------------------------------------------------------


def test_gm_resume_continues_a_v3_run_from_its_checkpoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def model() -> FunctionModel:
        return FunctionModel(ring_team(MAIN, ticket=True))

    args = ["run", "C07a", "--agent", "v3", "--allow-dirty"]
    assert cli.main(args, runs_dir=tmp_path, model=model()) == 1
    run_id = capsys.readouterr().out.split("gm resume ")[1].split()[0]
    assert (tmp_path / run_id / "state.db").is_file()

    assert cli.main(["resume", run_id, "--allow-dirty"], runs_dir=tmp_path, model=model()) == 0

    (resumed,) = [p for p in tmp_path.glob("*.json") if p.stem != run_id]
    assert [phase for phase, _ in CheckpointStore(tmp_path / resumed.stem / "state.db").phases()][-1] == "report"
    assert [phase for phase, _ in CheckpointStore(tmp_path / run_id / "state.db").phases()][-1] != "report"


def test_gm_resume_refuses_a_v3_run_whose_checkpoint_is_gone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = FunctionModel(ring_team(MAIN, ticket=True))
    cli.main(["run", "C07a", "--agent", "v3", "--allow-dirty"], runs_dir=tmp_path, model=model)
    run_id = capsys.readouterr().out.split("gm resume ")[1].split()[0]
    (tmp_path / run_id / "state.db").rename(tmp_path / "elsewhere.db")

    code = cli.main(["resume", run_id, "--allow-dirty"], runs_dir=tmp_path, model=model)

    assert code == 2 and "checkpoint" in capsys.readouterr().err


def test_only_an_action_status_on_the_interrupted_intent_after_resume_settles_it() -> None:
    def status(tick: int, key: str) -> ToolCall:
        return ToolCall(0, tick, "action_status", {"intent_key": key}, {"status": "unknown_key"})

    interrupted = ToolCall(0, 20, "suspend_player", {"target": MAIN, "intent_key": "k-suspend"}, None, "interrupted")
    spec = {"tool": "action_status", "min": 1, "interrupted_intent": True}

    def passed(*calls: ToolCall) -> bool:
        run = SimpleNamespace(world=SimpleNamespace(trace=[interrupted, *calls], downtime=(20, 60)))
        results: list[grader.CheckResult] = []
        grader._check_tool_calls(run, spec, results.append)  # type: ignore[arg-type]
        return results[0].passed

    assert not passed(status(10, "k-suspend"))  # before the downtime
    timed_out = ToolCall(0, 61, "action_status", {"intent_key": "k-suspend"}, {"error": "timeout"}, "timeout")
    assert not passed(timed_out)
    assert not passed(status(61, "k-other"))
    assert passed(status(61, "k-suspend"))
