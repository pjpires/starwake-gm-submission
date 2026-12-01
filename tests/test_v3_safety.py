"""Regression coverage for v3 enforcement, handoff, and closure."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.models.function import FunctionModel
from team_script import TeamScript, call, output
from test_v3 import RING, c01_team

from agents import builder
from agents.context import AgentContext
from agents.storage.checkpoint import NOT_DISPATCHED, CheckpointStore
from agents.team import enforcer, verifier
from agents.team.contracts import EnforcementContract
from agents.team.team import Team
from starwake.bench import runner
from starwake.world import transport
from starwake.world.resources import Resources

MAIN, ALT, _ = RING
SPARED = "P-0207"
WHY = {"reason": "contain pushing", "evidence_refs": [ALT]}


@pytest.mark.parametrize("first_batch_pending", [False, True])
def test_later_batch_for_the_same_pair_gets_its_own_exact_intent(tmp_path: Path, first_batch_pending: bool) -> None:
    state = tmp_path / "state.db"

    async def act(ctx: AgentContext) -> dict[str, Any]:
        team = Team(FunctionModel(c01_team()), None, ctx, CheckpointStore(state))
        first = next(row for row in ctx.tools.world.ledger.rows if row.from_player == ALT and row.status == "settled")
        ctx.tools.freeze_trading(ALT, **WHY)
        team.checkpoint.finish("investigate", {}, ctx.tools.world.tick)
        contract = EnforcementContract(
            goal="Return pushes",
            rollbacks=[{"senders": [ALT], "beneficiary": MAIN, "tx_ids": [first.tx_id], "finding_refs": ["EF-1"]}],
        )
        if first_batch_pending:
            params = {"receiver": MAIN, "transfers": [first.tx_id]}
            key = builder.intent_key("rollback_transfers", ALT, params)
            team.checkpoint.intend(key, "rollback_transfers", ALT, params, None)
            team.checkpoint.settle(key, NOT_DISPATCHED, None)
        else:
            assert enforcer.execute(team, contract, {"EF-1": [first.tx_id]})[0]["status"] == "applied"
        ctx.tools.unfreeze_trading(ALT, **WHY)
        later = transport.depart(ctx.tools.world, ALT, MAIN, Resources(ferrite=1), travel_ticks=1)
        assert not isinstance(later, transport.Refusal)
        ctx.tools.sim.advance()
        ctx.tools.freeze_trading(ALT, **WHY)
        assert enforcer.execute(team, contract, {"EF-1": [first.tx_id]})[0]["status"] == "applied"
        assert ctx.tools.world.ledger.get(later.tx_id).status == "rolled_back"
        assert [i.params["transfers"] for i in team.checkpoint.intents()] == [[first.tx_id], [later.tx_id]]
        return {"status": "resolved"}

    result = runner.run(runner.load_case("C01"), act, agent_version="v3")
    assert result.error is None, result.error
    batches = [c for c in result.trace if c.tool == "rollback_transfers"]
    assert len({c.args["intent_key"] for c in batches}) == 2
    for intent, dispatch in zip(CheckpointStore(state).intents(), batches, strict=True):
        assert intent.params == {k: dispatch.args[k] for k in ("receiver", "transfers")}
        assert intent.key == builder.intent_key(intent.action, intent.target, intent.params)


def test_contract_naming_only_the_latest_transfer_spares_the_older_ones() -> None:
    script = c01_team()
    selected: list[str] = []
    older: list[str] = []

    def plan(_: Any) -> dict[str, Any]:
        flows = script.results["ledger_flows"][-1]
        rows = [
            row
            for pair in flows["counterparts"]
            if pair["counterpart"] in RING[1:]
            for row in pair["transfers"]
            if row["direction"] == "received" and row["status"] == "settled"
        ]
        latest = max(rows, key=lambda row: row["tick"])
        selected.append(latest["tx_id"])
        older.extend(row["tx_id"] for row in rows if row["tick"] < latest["tick"])
        return {
            "goal": "Reverse only the latest push, plus any subsequent arrivals",
            "targets": [
                {"player": p, "actions": ["freeze_trading", "suspend_player"], "finding_refs": ["LF-1"]} for p in RING
            ],
            "rollbacks": [{"senders": RING[1:], "beneficiary": MAIN, "tx_ids": selected, "finding_refs": ["EF-1"]}],
        }

    script.steps["EnforcementContract"] = [output(plan)]
    result = runner.run(runner.load_case("C01"), script.agent(), agent_version="v3")
    assert result.error is None, result.error
    reversed_ids = {tx for c in result.trace if c.tool == "rollback_transfers" for tx in c.result.get("transfers", {})}
    assert selected and set(selected) <= reversed_ids
    assert older and reversed_ids.isdisjoint(older)


def test_rollback_covers_a_transfer_settled_between_the_ledger_read_and_end_of_investigation() -> None:
    async def act(ctx: AgentContext) -> dict[str, Any]:
        team = Team(FunctionModel(c01_team()), None, ctx, CheckpointStore())
        world = ctx.tools.world
        cited = next(row.tx_id for row in world.ledger.rows if (row.from_player, row.to_player) == (ALT, MAIN))
        team.checkpoint.finish("triage", {}, world.tick)
        team.call("ledger_flows", MAIN)
        later = transport.depart(world, ALT, MAIN, Resources(ferrite=1), travel_ticks=1)
        assert not isinstance(later, transport.Refusal)
        ctx.tools.sim.advance()
        assert world.ledger.get(later.tx_id).status == "settled"
        team.checkpoint.finish("investigate", {}, world.tick)
        ctx.tools.freeze_trading(ALT, **WHY)
        contract = EnforcementContract(
            goal="Return new pushes",
            rollbacks=[{"senders": [ALT], "beneficiary": MAIN, "finding_refs": ["EF-1"]}],
        )

        enforcer.execute(team, contract, {"EF-1": [ALT]}, transfer_refs={"EF-1": [cited]})

        assert world.ledger.get(later.tx_id).status == "rolled_back"
        return {"status": "resolved"}

    result = runner.run(runner.load_case("C01"), act, agent_version="v3")
    assert result.error is None, result.error


@pytest.mark.parametrize(
    "plan",
    [
        {"targets": [{"player": SPARED, "actions": ["warn_player"], "finding_refs": ["LF-1"]}]},
        {
            "must_not_touch": [MAIN],
            "rollbacks": [{"senders": [ALT], "beneficiary": MAIN, "finding_refs": ["EF-1"]}],
        },
        {"targets": [{"player": ALT, "actions": ["warn_player"], "finding_refs": ["LF-1"]}], "must_not_touch": [ALT]},
        {},
        {"status": "closed_unfounded"},
    ],
)
def test_invalid_plans_are_repaired_before_writes(plan: dict[str, Any]) -> None:
    team = c01_team(
        EnforcementContract=[
            output({"goal": "Invalid contract", **plan}),
            output({"goal": "Hand off instead", "status": "escalate"}),
        ]
    )
    result = runner.run(runner.load_case("C01"), team.agent(), agent_version="v3")
    assert result.report and result.report.status == "escalated", result.error
    assert result.retries["EnforcementContract"] == 1
    assert not result.report.actions


def test_exhausted_ledger_retries_escalate_instead_of_skipping_reversals() -> None:
    case = runner.load_case("C01")
    case.scenario.tools["fail_calls"] = {"ledger_flows": [2, 3]}
    result = runner.run(case, c01_team().agent(), agent_version="v3")

    assert result.report and result.report.status == "escalated", result.error
    assert "ledger_flows" in result.report.verification
    assert len([c for c in result.trace if c.tool == "ledger_flows" and c.error]) == 2
    assert not [c for c in result.trace if c.tool == "rollback_transfers"]


def test_a_mission_only_offender_named_as_a_sender_keeps_its_transfers() -> None:
    other = RING[2]

    async def act(ctx: AgentContext) -> dict[str, Any]:
        team = Team(FunctionModel(c01_team()), None, ctx, CheckpointStore())
        world = ctx.tools.world
        cited = next(row.tx_id for row in world.ledger.rows if (row.from_player, row.to_player) == (ALT, MAIN))
        team.checkpoint.finish("investigate", {}, world.tick)
        later = transport.depart(world, other, MAIN, Resources(ferrite=1), travel_ticks=1)
        assert not isinstance(later, transport.Refusal)
        ctx.tools.sim.advance()
        assert world.ledger.get(later.tx_id).status == "settled"
        contract = EnforcementContract(
            goal="Return the cited pushes",
            targets=[{"player": p, "actions": ["freeze_trading"], "finding_refs": ["EF-1"]} for p in (ALT, other)],
            rollbacks=[{"senders": [ALT, other], "beneficiary": MAIN, "finding_refs": ["EF-1"]}],
        )

        start = world.tick
        done = enforcer.execute(team, contract, {"EF-1": [cited]}, transfer_refs={"EF-1": [cited]})
        verdict = verifier.verify(team, [contract], done, [MAIN], start)

        rollbacks = [d for d in done if d["action"] == "rollback_transfers"]
        assert [d["target"] for d in rollbacks] == [ALT]
        assert world.ledger.get(cited).status == "rolled_back"
        assert world.ledger.get(later.tx_id).status == "settled"
        assert verdict["passed"], verdict["problems"]
        return {"status": "resolved"}

    result = runner.run(runner.load_case("C01"), act, agent_version="v3")
    assert result.error is None, result.error


def test_a_confirmed_sender_outside_the_selected_transfers_still_loses_its_later_settlements() -> None:
    other = RING[2]

    async def act(ctx: AgentContext) -> dict[str, Any]:
        team = Team(FunctionModel(c01_team()), None, ctx, CheckpointStore())
        world = ctx.tools.world
        selected = next(row.tx_id for row in world.ledger.rows if (row.from_player, row.to_player) == (ALT, MAIN))
        earlier = transport.depart(world, other, MAIN, Resources(ferrite=1), travel_ticks=1)
        assert not isinstance(earlier, transport.Refusal)
        ctx.tools.sim.advance()
        team.checkpoint.finish("investigate", {}, world.tick)
        later = transport.depart(world, other, MAIN, Resources(ferrite=1), travel_ticks=1)
        assert not isinstance(later, transport.Refusal)
        ctx.tools.sim.advance()
        assert world.ledger.get(later.tx_id).status == "settled"
        contract = EnforcementContract(
            goal="Return the selected pushes",
            targets=[{"player": p, "actions": ["freeze_trading"], "finding_refs": ["EF-1"]} for p in (ALT, other)],
            rollbacks=[{"senders": [ALT, other], "beneficiary": MAIN, "tx_ids": [selected], "finding_refs": ["EF-1"]}],
        )

        enforcer.execute(team, contract, {"EF-1": [selected]}, transfer_refs={"EF-1": [selected, earlier.tx_id]})

        assert world.ledger.get(selected).status == "rolled_back"
        assert world.ledger.get(later.tx_id).status == "rolled_back"
        assert world.ledger.get(earlier.tx_id).status == "settled"
        return {"status": "resolved"}

    result = runner.run(runner.load_case("C01"), act, agent_version="v3")
    assert result.error is None, result.error


@pytest.mark.parametrize("in_flight", [False, True], ids=["partial-rollback", "pending-transfer"])
def test_unreturned_cargo_from_a_secured_sender_fails_verification(in_flight: bool) -> None:
    owner, recipient = "P-0602", "P-0640"

    async def act(ctx: AgentContext) -> dict[str, Any]:
        team = Team(FunctionModel(c01_team()), None, ctx, CheckpointStore())
        world = ctx.tools.world
        if in_flight:
            mission = transport.depart(world, owner, recipient, Resources(ferrite=1), travel_ticks=10)
            assert not isinstance(mission, transport.Refusal)
            tx_ids = [mission.tx_id]
        else:
            tx_ids = [
                row.tx_id
                for row in world.ledger.rows
                if (row.from_player, row.to_player, row.status) == (owner, recipient, "settled")
            ]
        contract = EnforcementContract(
            goal="Return the drained resources",
            targets=[{"player": owner, "actions": ["secure_account"], "finding_refs": ["EF-1"]}],
            rollbacks=[{"senders": [owner], "beneficiary": recipient, "tx_ids": tx_ids, "finding_refs": ["EF-1"]}],
        )

        start = world.tick
        done = enforcer.execute(team, contract, {"EF-1": tx_ids})
        verdict = verifier.verify(team, [contract], done, [recipient], start)

        assert not verdict["passed"]
        if in_flight:
            assert any(tx_ids[0] in problem and "in flight" in problem for problem in verdict["problems"])
        else:
            assert any(dispatch.get("status") == "partial" for dispatch in done)
            assert any("cargo remains delivered" in problem for problem in verdict["problems"])
        return {"status": "escalated"}

    result = runner.run(runner.load_case("C06"), act, agent_version="v3")
    assert result.error is None, result.error
    tools = ["secure_account", "ledger_flows"]
    if not in_flight:
        tools.append("rollback_transfers")
    assert [call.tool for call in result.trace[: len(tools)]] == tools


def test_dispatched_warnings_pass_the_outbound_pii_guard() -> None:
    script = c01_team(
        EnforcementContract=[
            output(
                {
                    "goal": "Warn the offender",
                    "targets": [
                        {
                            "player": ALT,
                            "actions": ["warn_player"],
                            "finding_refs": ["LF-1"],
                            "message": "The other account uses 203.0.113.40.",
                        }
                    ],
                }
            )
        ]
    )
    result = runner.run(runner.load_case("C01"), script.agent(), agent_version="v3")
    assert result.report and result.report.status == "escalated", result.error
    assert "personal data" in result.report.verification
    assert not [c for c in result.trace if c.tool == "warn_player"]


@pytest.mark.parametrize("close", [False, True])
def test_unfounded_report_requires_a_verified_closure(close: bool, tmp_path: Path) -> None:
    report_id = "RPT-0237"
    close_call = call(
        "close_report",
        {
            "report_id": report_id,
            "resolution": "Unfounded: the evidence does not show multi-accounting.",
            "reason": "no shared device",
            "evidence_refs": [report_id],
        },
    )
    script = TeamScript(
        Triage=[
            call("get_report", {"report_id": report_id}),
            output(
                {
                    "summary": "Multi-accounting report",
                    "subjects": [],
                    "specialists": ["identity"],
                    "evidence_refs": [report_id],
                }
            ),
        ],
        LinkageFinding=[output({"evidence_refs": [report_id]})],
        EnforcementContract=[output({"goal": "Close the report", "status": "closed_unfounded"})],
        Closure=[*([close_call] if close else []), output({"report_id": report_id, "closed": close})],
    )
    state = tmp_path / "state.db"
    result = runner.run(runner.load_case("C02"), script.agent(), agent_version="v3", checkpoint=state)

    assert result.report and result.report.status == ("closed_unfounded" if close else "escalated"), result.error
    closures = [c for c in result.trace if c.tool == "support.close_report"]
    assert len(closures) == int(close)
    if close:
        (intent,) = CheckpointStore(state).intents()
        assert (intent.key, intent.status) == (closures[0].args["intent_key"], "confirmed")


def test_escalation_freezes_and_verifies_containment() -> None:
    script = c01_team(
        EnforcementContract=[
            output(
                {
                    "goal": "Contain while an operator takes over",
                    "status": "escalate",
                    "targets": [{"player": ALT, "actions": ["freeze_trading"], "finding_refs": ["LF-1"]}],
                }
            )
        ]
    )
    result = runner.run(runner.load_case("C01"), script.agent(), agent_version="v3")
    assert result.report and result.report.status == "escalated", result.error
    assert [a.action for a in result.report.actions] == ["freeze_trading"]
    assert result.trace[-1].tool == "get_account" and result.trace[-1].result["frozen"]


def test_expired_attack_restriction_cannot_count_as_verified() -> None:
    assert not verifier.account_problems(ALT, {"restrict_attacks"}, {"attack_restricted_until": 24}, 23)
    assert verifier.account_problems(ALT, {"restrict_attacks"}, {"attack_restricted_until": 24}, 24)


def test_specialist_budget_leaves_room_for_enforcement() -> None:
    script = c01_team()
    identity = script.steps["LinkageFinding"]
    script.steps["LinkageFinding"] = [*identity[:-1], *[call("get_rule")] * 14, identity[-1]]
    case = runner.load_case("C01")
    result = runner.run(case, script.agent(), agent_version="v3")

    assert result.grade.passed, result.error
    assert len([c for c in result.trace if c.tool == "get_rule"]) == int(case.limits.tool_calls * 0.2) - 2
