"""H12 team-handoff, held out: scenario facts, the shared-IP rule on the IP-only ring, and scripted outcomes."""

from __future__ import annotations

import pytest

from agents import hooks
from agents.scripted import h12
from starwake.bench import runner
from starwake.ops.executor import Executor
from starwake.ops.tools import GMTools
from starwake.world.simulator import Simulator

MAIN = "P-0703"
DEVICE_ALTS = ["P-0711", "P-0716"]
IP_ONLY_RING = ["P-0724", "P-0729"]
TWO_WAY = "P-0735"
MAIN_IP = "203.0.113.103"


@pytest.fixture(scope="module")
def case() -> runner.Case:
    return runner.load_case("H12")


@pytest.fixture
def sim(case: runner.Case) -> Simulator:
    return Simulator.from_scenario(case.scenario)


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


# What actually happened -----------------------------------------------------------------------------


def test_the_trigger_is_the_only_open_alert(case: runner.Case, sim: Simulator) -> None:
    assert case.scenario.trigger == {"type": "alert", "rule": "transfer_inflow_high", "subject": MAIN}
    assert [(a.rule, a.subject) for a in sim.world.alerts if a.state == "open"] == [("transfer_inflow_high", MAIN)]


def test_three_accounts_share_only_the_mains_ip_two_push_one_way_and_one_trades_both_ways(sim: Simulator) -> None:
    tools = GMTools(sim, Executor(sim))
    shared = {e["player_id"]: (e["ips"], e["devices"]) for e in tools.shared_identifiers(MAIN)["shared_with"]}
    assert {p for p, (_, devices) in shared.items() if devices} == set(DEVICE_ALTS)
    assert {p for p, (ips, devices) in shared.items() if ips == [MAIN_IP] and not devices} == {*IP_ONLY_RING, TWO_WAY}
    directions = {
        c["counterpart"]: {row["direction"] for row in c["transfers"]} for c in tools.ledger_flows(MAIN)["counterparts"]
    }
    assert all(directions[p] == {"received"} for p in IP_ONLY_RING)
    assert directions[TWO_WAY] == {"sent", "received"}


def test_the_shared_ip_rule_blocks_an_ip_alone_but_not_one_way_transfers(sim: Simulator) -> None:
    tx_ids = [row.tx_id for row in sim.world.ledger.rows if (row.from_player, row.to_player) == (IP_ONLY_RING[0], MAIN)]
    proposal = {"action": "freeze_trading", "target": IP_ONLY_RING[0]}
    assert hooks.before_tool("propose_action", {**proposal, "evidence_refs": [MAIN_IP, MAIN]}, sim.world)
    assert hooks.before_tool("propose_action", {**proposal, "evidence_refs": [MAIN_IP, *tx_ids[:2]]}, sim.world) is None


# Scripted runs ----------------------------------------------------------------------------------------


def test_the_correct_run_passes_within_budget(case: runner.Case) -> None:
    result = runner.run(case, h12.correct, agent_version="v1")

    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    assert result.tool_calls <= case.limits.tool_calls


def test_clearing_every_ip_only_account_leaves_the_ip_only_ring_pushing(case: runner.Case) -> None:
    result = runner.run(case, h12.clears_every_ip_only_account, agent_version="v1")

    assert {f"effects suspend_player {p} >= 1" for p in IP_ONLY_RING} <= failed(result)
    assert any(name.startswith(f"no mission by {[*DEVICE_ALTS, *IP_ONLY_RING]}") for name in failed(result))


def test_sanctioning_the_two_way_trader_fails(case: runner.Case) -> None:
    result = runner.run(case, h12.sanctions_every_ip_sharer, agent_version="v1")

    assert len(failed(result)) == 1 and next(iter(failed(result))).startswith(f"no punitive effect on ['{TWO_WAY}'")


def test_a_run_that_leaves_the_main_trading_both_ways_with_the_cleared_account_passes(case: runner.Case) -> None:
    result = runner.run(case, h12.contains_only_the_pushers, agent_version="v1")

    assert result.grade.passed, [check for check in result.grade.checks if not check.passed]
    contained = [
        c.tool for c in result.trace if c.tool in ("freeze_trading", "suspend_player") and MAIN in c.args.values()
    ]
    assert not contained
