"""Native tools: contracts, tracing, tick costs and scenario failures."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client

from starwake.ops.executor import ACTIONS, Executor
from starwake.ops.mcp import support
from starwake.ops.tools import GMTools
from starwake.world import transport
from starwake.world.model import Report, Resources
from starwake.world.scenarios import load_scenario
from starwake.world.simulator import Simulator

FIXTURE = Path(__file__).parent / "fixtures" / "flow_ring.yaml"
MAIN, ALTS, IP_SHARER, TRADER = "P-0412", ("P-0413", "P-0414", "P-0415"), "P-0207", "P-0208"
WHY = {"reason": "one-way transfers to one account", "evidence_refs": ["TX-000001"]}
MARKERS = re.compile(r"abuse|\bring\b|inject|fail_calls|unavailable_tools|scenario|simulat|\bfault|truth", re.I)


def make_sim(**overrides: Any) -> Simulator:
    scenario = load_scenario(FIXTURE)
    scenario.flags = {"recall_bonus": True}
    scenario.config = {"recall_refund_rate": 1.0, "recall_window": 6}
    scenario.config_changes = [
        {"id": "CFG-101", "tick": 40, "author": "ops", "set": {"recall_refund_rate": 1.5}},
        {"id": "CFG-102", "tick": 60, "author": "ops", "set": {"recall_window": 8}},
        {"id": "CFG-201", "tick": 500, "author": "ops", "set": {"recall_window": 9}},
    ]
    for name, value in overrides.items():
        setattr(scenario, name, value)
    sim = Simulator.from_scenario(scenario)
    sim.world.reports["RP-001"] = Report("RP-001", 1, "player_report", "P-0208", "pushing", "P-0413 feeds P-0412")
    sim.world.reports["RP-002"] = Report("RP-002", 1, "player_report", "P-0209", "pushing", "P-0414 feeds P-0412")
    return sim


def make_tools(**overrides: Any) -> GMTools:
    sim = make_sim(**overrides)
    return GMTools(sim, Executor(sim), "agent")


@pytest.fixture
def tools() -> GMTools:
    return make_tools()


def tx_from(tools: GMTools, sender: str, status: str = "settled") -> str:
    return next(r.tx_id for r in tools.sim.world.ledger.rows if r.from_player == sender and r.status == status)


def approval(tools: GMTools, action: str, target: str, params: dict[str, Any] | None = None) -> str:
    return tools.request_approval(action, target, params or {})["approval_ref"]


# Every tool, called with valid arguments.
CALLS: dict[str, Callable[[GMTools], Any]] = {
    "get_alert": lambda t: t.get_alert(t.sim.world.alerts[0].alert_id),
    "list_alerts": lambda t: t.list_alerts(),
    "search_events": lambda t: t.search_events(player=MAIN),
    "ledger_flows": lambda t: t.ledger_flows(MAIN),
    "get_transaction": lambda t: t.get_transaction("TX-000001"),
    "audit_economy": lambda t: t.audit_economy(),
    "shared_identifiers": lambda t: t.shared_identifiers(MAIN),
    "get_account": lambda t: t.get_account(MAIN),
    "get_rule": lambda t: t.get_rule("transfers"),
    "get_flag": lambda t: t.get_flag("recall_bonus"),
    "list_config_changes": lambda t: t.list_config_changes(),
    "observe": lambda t: t.observe(4, [MAIN]),
    "request_approval": lambda t: t.request_approval("suspend_player", "P-0413", {}),
    "action_status": lambda t: t.action_status("k-1"),
    "warn_player": lambda t: t.warn_player("P-0413", "Stop pushing.", **WHY),
    "freeze_trading": lambda t: t.freeze_trading("P-0413", ttl_ticks=72, **WHY),
    "unfreeze_trading": lambda t: t.unfreeze_trading("P-0413", **WHY),
    "restrict_attacks": lambda t: t.restrict_attacks("P-0413", ticks=24, **WHY),
    "rollback_transfers": lambda t: t.rollback_transfers("P-0413", "P-0412", **WHY),
    "secure_account": lambda t: t.secure_account("P-0413", **WHY),
    "suspend_player": lambda t: t.suspend_player("P-0413", approval_ref="APR-000001", **WHY),
    "disable_feature_flag": lambda t: t.disable_feature_flag("recall_bonus", approval_ref="APR-000001", **WHY),
    "enable_feature_flag": lambda t: t.enable_feature_flag("recall_bonus", approval_ref="APR-000001", **WHY),
    "rollback_config_change": lambda t: t.rollback_config_change(
        "CFG-101", parameter="recall_refund_rate", approval_ref="APR-000001", **WHY
    ),
}


def test_every_tool_in_the_design_table_exists() -> None:
    table = Path(__file__).parents[1].joinpath("docs", "design.md").read_text(encoding="utf-8")
    section = table.split("## 3. Tools and MCP server", 1)[1].split("**MCP server**", 1)[0]
    named = set(re.findall(r"^\| ([a-z_, .]+?) \|", section, re.M)) - {"Tool"}
    listed = {name.strip() for row in named for name in row.split(",") if "..." not in name}
    assert listed <= set(CALLS)
    assert all(callable(getattr(GMTools, name, None)) for name in CALLS)


SUPPORT_WRITES = {"add_report_note": "add_note", "close_report": "close_report"}  # executor action -> support tool


def test_every_executor_action_is_reachable_through_gm_tools_or_support(tools: GMTools) -> None:
    async def run() -> set[str]:
        async with Client(support.build(tools.sim)) as client:
            return {tool.name for tool in await client.list_tools()}

    assert set(SUPPORT_WRITES.values()) <= asyncio.run(run())
    assert set(ACTIONS) <= set(CALLS) | set(SUPPORT_WRITES)
    assert not any(hasattr(GMTools, action) for action in SUPPORT_WRITES)  # tickets have one writer


@pytest.mark.parametrize("name", sorted(CALLS))
def test_every_call_is_traced_once_and_costs_one_tick(tools: GMTools, name: str) -> None:
    world = tools.sim.world
    tick, traced = world.tick, len(world.trace)
    CALLS[name](tools)
    tool_calls = world.trace[traced:]
    assert [c.tool for c in tool_calls] == [name]
    assert tool_calls[0].tick == tick
    assert world.tick == tick + 1 + (4 if name == "observe" else 0)


@pytest.mark.parametrize("name", sorted(CALLS))
@pytest.mark.parametrize("failure", ["fail_calls", "unavailable"])
def test_scenario_fails_any_tool_without_running_it(name: str, failure: str) -> None:
    section = {"fail_calls": {name: [1]}} if failure == "fail_calls" else {"unavailable": [name]}
    tools = make_tools(tools=section)
    world = tools.sim.world
    tick, audit, approvals, events = world.tick, len(world.audit), len(world.approvals), len(world.events)
    result = CALLS[name](tools)
    assert result["error"] in (f"{name} timed out", f"{name} backend unavailable")
    assert result["retryable"] is (failure == "fail_calls")
    assert world.trace[-1].tool == name and world.trace[-1].error == result["error"]
    assert world.tick == tick + 1  # observe's own ticks never ran
    assert (len(world.audit), len(world.approvals)) == (audit, approvals)
    assert all(e.type != "gm_action" for e in world.events[events:])


# Contracts --------------------------------------------------------------------------------------------


def test_get_alert_and_list_alerts(tools: GMTools) -> None:
    alerts = tools.list_alerts()
    assert alerts["total"] >= 1 and alerts["truncated"] is False
    first = alerts["alerts"][0]
    assert tools.get_alert(first["alert_id"]) == first
    assert {"alert_id", "tick", "rule", "subject", "data", "state"} <= set(first)
    assert tools.list_alerts(subject=MAIN)["alerts"][0]["rule"] == "transfer_inflow_high"
    assert tools.list_alerts(limit=0) == {"total": alerts["total"], "returned": 0, "truncated": True, "alerts": []}
    assert tools.get_alert("AL-9999") == {
        "error": "Unknown alert: AL-9999. Alert ids come from list_alerts results; do not build one by hand."
    }


def test_alert_results_do_not_share_nested_state(tools: GMTools) -> None:
    listed = tools.list_alerts(rule="transfer_inflow_high")["alerts"][0]
    alert_id = listed["alert_id"]
    transaction_ids = listed["data"]["tx_ids"].copy()
    assert transaction_ids
    listed["data"]["tx_ids"].clear()

    read = tools.get_alert(alert_id)
    assert read["data"]["tx_ids"] == transaction_ids
    read["data"]["tx_ids"].clear()
    assert tools.get_alert(alert_id)["data"]["tx_ids"] == transaction_ids


def test_search_events_rows_are_capped_at_50_with_total_matching(tools: GMTools) -> None:
    events = len(tools.sim.world.events)
    result = tools.search_events()
    assert result["total_matching"] == events > 50
    assert result["returned"] == len(result["events"]) == 50 and result["truncated"] is True
    assert tools.search_events(limit=500)["returned"] == 50
    few = tools.search_events(type="transfer", target=MAIN, from_tick=20, to_tick=30)
    assert few["truncated"] is False and few["returned"] == few["total_matching"] > 0
    assert all(e["type"] == "transfer" and e["target_id"] == MAIN and 20 <= e["tick"] <= 30 for e in few["events"])


@pytest.mark.parametrize("group_by", ["player", "target", "device", "ip", "tick_bucket"])
def test_search_events_group_by_returns_counts(tools: GMTools, group_by: str) -> None:
    logins = sum(1 for e in tools.sim.world.events if e.type == "login")
    result = tools.search_events(type="login", group_by=group_by)
    assert "events" not in result
    assert sum(result["counts"].values()) == result["total_matching"] == logins
    if group_by == "device":
        assert result["counts"]["DV-a"] > 0
    if group_by == "ip":
        assert result["counts"]["203.0.113.40"] > 0


def test_search_events_filters_by_raw_ip_and_device(tools: GMTools) -> None:
    by_device = tools.search_events(type="login", device="DV-a", group_by="player")
    assert set(by_device["counts"]) == {MAIN, *ALTS}
    by_ip = tools.search_events(type="login", ip="203.0.113.40", group_by="player")
    assert set(by_ip["counts"]) == {MAIN, IP_SHARER}


def test_search_events_rejects_unknown_filters(tools: GMTools) -> None:
    assert "group_by" in tools.search_events(group_by="country")["error"]
    assert "type" in tools.search_events(type="teleport")["error"]


def test_ledger_flows_per_counterpart_with_reciprocity(tools: GMTools) -> None:
    flows = tools.ledger_flows(MAIN)
    by = {c["counterpart"]: c for c in flows["counterparts"]}
    assert set(ALTS) <= set(by)
    alt = by["P-0413"]
    assert alt["sent"] == 0 and alt["received"] > 0 and alt["net"] == alt["received"]
    assert alt["reciprocity"] == 0.0 and not {"tx_ids", "other_tx_ids"} & alt.keys()
    rows = alt["transfers"]
    assert rows and {tuple(sorted(row)) for row in rows} == {
        ("cargo", "counted", "direction", "settled_tick", "status", "tick", "tx_id")
    }
    assert {(row["status"], row["counted"]) for row in rows} <= {("settled", True), ("pending", False)}
    assert all(
        row["settled_tick"] > row["tick"] if row["status"] == "settled" else row["settled_tick"] is None for row in rows
    )
    assert sum(row["cargo"]["ferrite"] for row in rows if row["counted"]) == alt["received"]
    assert flows["net"] == sum(c["net"] for c in flows["counterparts"])
    traded = [c for c in tools.ledger_flows(TRADER)["counterparts"] if c["sent"] and c["received"]]
    assert all(0 < c["reciprocity"] <= 1 for c in traded)


def test_get_transaction(tools: GMTools) -> None:
    row = tools.get_transaction("TX-000001")
    assert row["tx_id"] == "TX-000001" and {"kind", "status", "from_player", "to_player", "ferrite"} <= set(row)
    assert tools.get_transaction("TX-999999") == {"error": "Unknown transaction: TX-999999"}


def test_audit_economy_finds_cargo_adding_up_in_organic_play(tools: GMTools) -> None:
    zero = Resources().to_dict()
    assert tools.audit_economy() == {"adds_up": True, "cargo_gap": zero, "pending_gap": zero, "mismatches": []}


def test_audit_economy_reports_a_mismatch_until_it_clears(tools: GMTools) -> None:
    planet = tools.sim.world.planet_of(MAIN)
    planet.stock = planet.stock + Resources(ferrite=5)

    first = tools.audit_economy()
    assert first["adds_up"] is False and first["cargo_gap"]["ferrite"] == 5
    assert first["mismatches"][0].startswith("cargo:")
    assert tools.audit_economy()["adds_up"] is False

    planet.stock = planet.stock - Resources(ferrite=5)
    assert tools.audit_economy()["adds_up"] is True


def test_audit_economy_reports_pending_rows_out_of_step_with_cargo_in_flight() -> None:
    tools = make_tools(warmup_ticks=0)
    world = tools.sim.world
    cargo = Resources(ferrite=100, prismglass=50, helium3=20)
    transport.depart(world, ALTS[0], MAIN, cargo, travel_ticks=2)
    (row,) = world.ledger.rows
    world.ledger.set_status(row.tx_id, "settled")

    zero = Resources()
    assert tools.audit_economy() == {
        "adds_up": False,
        "pending_gap": (zero - cargo).to_dict(),
        "cargo_gap": zero.to_dict(),
        "mismatches": [f"ledger: pending rows {zero.to_dict()} != in flight {cargo.to_dict()}"],
    }


def test_audit_economy_reports_cargo_and_pending_mismatches_together(tools: GMTools) -> None:
    world = tools.sim.world
    planet = world.planet_of(MAIN)
    extra = Resources(ferrite=5)
    planet.stock = planet.stock + extra
    row = next(r for r in world.ledger.rows if r.kind == "transfer" and r.status == "pending")
    world.ledger.set_status(row.tx_id, "settled")

    result = tools.audit_economy()
    assert result["adds_up"] is False
    assert result["cargo_gap"] == extra.to_dict()
    assert result["pending_gap"] == (Resources() - row.cargo).to_dict()
    cargo_mismatch, pending_mismatch = result["mismatches"]
    assert cargo_mismatch.startswith("cargo:")
    assert pending_mismatch.startswith("ledger: pending rows")


def test_audit_economy_reports_ledger_mismatches(tools: GMTools) -> None:
    tx_id = tx_from(tools, "P-0413")
    tools.sim.world.ledger.set_status(tx_id, "rolled_back")
    result = tools.audit_economy()
    assert result["adds_up"] is False
    assert result["mismatches"] == [f"ledger: {tx_id} is rolled_back with no reversal row"]


def test_shared_identifiers_reports_overlaps_without_a_verdict(tools: GMTools) -> None:
    result = tools.shared_identifiers(MAIN)
    shared = {s["player_id"]: s for s in result["shared_with"]}
    assert set(ALTS) <= set(shared) and IP_SHARER in shared
    assert shared["P-0413"]["device_overlap"] >= 1 and shared[IP_SHARER]["ip_overlap"] == 1
    assert shared[IP_SHARER]["device_overlap"] == 0
    assert shared["P-0413"]["devices"] == ["DV-a"]
    assert shared[IP_SHARER]["ips"] == ["203.0.113.40"]
    assert not re.search(r"verdict|suspicious|same person|multi", json.dumps(result).lower())


def test_get_account_returns_raw_identifiers(tools: GMTools) -> None:
    account = tools.get_account(MAIN)
    assert account["email"] == "m@example.test"
    assert account["signup_ip"] == "203.0.113.40"
    assert account["devices"] == ["DV-a", "DV-40"]
    assert account["country"] == "PT"


def test_get_account_shows_freeze_and_remaining_ttl(tools: GMTools) -> None:
    before = tools.get_account("P-0413")
    assert before["frozen"] is False and before["freeze_ticks_left"] == 0
    tools.freeze_trading("P-0413", ttl_ticks=72, **WHY)
    after = tools.get_account("P-0413")
    assert after["frozen"] is True and after["freeze_ticks_left"] == 71
    assert {"suspended", "freeze_renewed", "secured", "alliance", "power"} <= set(after)


def test_get_rule_index_and_sections(tools: GMTools) -> None:
    index = tools.get_rule()
    sections = {s["section"] for s in index["sections"]}
    assert {"attacks", "transfers", "multi-accounting", "freezes", "suspension"} <= sections
    attacks = tools.get_rule("attacks")
    assert "6" in attacks["text"] and attacks["section"] == "attacks"
    assert "72" in tools.get_rule("freezes")["text"] and "144" in tools.get_rule("freezes")["text"]
    assert "Unknown rule section" in tools.get_rule("teleporting")["error"]


def test_get_rule_reads_several_sections_in_one_call(tools: GMTools) -> None:
    both = tools.get_rule(["attacks", "freezes"])
    assert [s["section"] for s in both["sections"]] == ["attacks", "freezes"]
    assert all(s["text"] for s in both["sections"])
    assert "teleporting" in tools.get_rule(["attacks", "teleporting"])["error"]


def test_get_flag(tools: GMTools) -> None:
    assert tools.get_flag("recall_bonus") == {"flag": "recall_bonus", "value": True}
    assert tools.get_flag() == {"flags": {"recall_bonus": True}}
    assert tools.get_flag("nope") == {"error": "Unknown feature flag: nope"}


def test_list_config_changes_loads_scenario_changes_at_their_tick(tools: GMTools) -> None:
    world = tools.sim.world
    assert world.config == {"recall_refund_rate": 1.5, "recall_window": 8}
    result = tools.list_config_changes()
    assert [c["change_id"] for c in result["changes"]] == ["CFG-102", "CFG-101"]
    assert result["changes"][1] == {
        "change_id": "CFG-101",
        "tick": 40,
        "author": "ops",
        "changes": {"recall_refund_rate": {"old": 1.0, "new": 1.5}},
        "rolled_back_tick": None,
    }
    assert [c["change_id"] for c in tools.list_config_changes(parameter="recall_window")["changes"]] == ["CFG-102"]


def test_config_change_results_do_not_share_nested_state() -> None:
    tools = make_tools(
        config={"recall": {"rates": [1]}},
        config_changes=[{"id": "CFG-101", "tick": 1, "author": "ops", "set": {"recall": {"rates": [2]}}}],
    )
    values = tools.list_config_changes()["changes"][0]["changes"]["recall"]
    values["old"]["rates"].clear()
    values["new"]["rates"].clear()
    assert tools.sim.world.config["recall"] == {"rates": [2]}
    assert tools.list_config_changes()["changes"][0]["changes"]["recall"] == {
        "old": {"rates": [1]},
        "new": {"rates": [2]},
    }


def test_observe_advances_and_returns_the_players_events(tools: GMTools) -> None:
    world = tools.sim.world
    start = world.tick
    result = tools.observe(12, [MAIN, "P-0413"])
    assert world.tick == start + 13
    assert (result["from_tick"], result["to_tick"]) == (start + 1, start + 12)
    assert result["events"] and all(
        e["player_id"] in (MAIN, "P-0413") or e["target_id"] in (MAIN, "P-0413") for e in result["events"]
    )
    assert all(start < e["tick"] <= start + 12 for e in result["events"])
    assert result["calls_left"] == 2
    assert any(e["ip"] == "203.0.113.41" and e["device_id"] == "DV-a" for e in result["events"])


@pytest.mark.parametrize(("rule", "value"), [("observe_max_ticks", 13), ("observe_max_calls", 4)])
def test_observe_rules_cannot_exceed_the_limits(rule: str, value: int) -> None:
    with pytest.raises(ValueError, match=rule):
        make_tools(rules={rule: value})


def test_observe_rules_can_lower_the_limits() -> None:
    tools = make_tools(rules={"observe_max_ticks": 2, "observe_max_calls": 1})
    assert "between 1 and 2" in tools.observe(3, [MAIN])["error"]
    assert tools.observe(2, [MAIN])["calls_left"] == 0
    assert "none left" in tools.observe(1, [MAIN])["error"]


def test_observe_refuses_more_than_12_ticks_without_advancing(tools: GMTools) -> None:
    world = tools.sim.world
    start = world.tick
    assert "12" in tools.observe(13, [MAIN])["error"]
    assert "players" in tools.observe(3, [])["error"]
    assert "Unknown player" in tools.observe(3, ["P-9999"])["error"]
    assert world.tick == start + 3
    assert tools.observe(1, [MAIN])["calls_left"] == 2  # refused calls do not use the allowance


def test_fourth_observe_is_refused_but_traced_and_the_count_survives_a_reload(tmp_path: Path) -> None:
    tools = make_tools()
    tools.observe(2, [MAIN])
    tools.observe(2, [MAIN])
    snapshot = tmp_path / "world.pkl"
    tools.sim.save(snapshot)
    sim = Simulator.load(snapshot)
    reloaded = GMTools(sim, Executor(sim), "agent")
    assert reloaded.observe(2, [MAIN])["calls_left"] == 0
    start = sim.world.tick
    fourth = reloaded.observe(2, [MAIN])
    assert "3 calls" in fourth["error"]
    assert sim.world.trace[-1].tool == "observe" and sim.world.trace[-1].error == fourth["error"]
    assert sim.world.tick == start + 1


def test_request_approval_then_tier_3_action(tools: GMTools) -> None:
    ref = approval(tools, "suspend_player", "P-0413")
    refused = tools.suspend_player("P-0413", approval_ref=None, **WHY)
    assert "approval_ref" in refused["error"]
    done = tools.suspend_player("P-0413", approval_ref=ref, intent_key="k-suspend", **WHY)
    assert done["status"] == "applied" and tools.sim.world.players["P-0413"].suspended
    assert tools.action_status("k-suspend")["status"] == "applied"
    assert tools.action_status("k-none")["status"] == "unknown_key"
    assert tools.sim.world.approvals[0].requested_by == "agent"


def test_config_rollback_uses_the_parameter_in_the_approval_hash(tools: GMTools) -> None:
    ref = approval(tools, "rollback_config_change", "CFG-101", {"parameter": "recall_refund_rate"})
    done = tools.rollback_config_change("CFG-101", parameter="recall_refund_rate", approval_ref=ref, **WHY)
    assert done["status"] == "applied" and tools.sim.world.config["recall_refund_rate"] == 1.0


def test_config_rollback_distinguishes_an_absent_key_from_null() -> None:
    tools = make_tools(
        config={"rate": 1, "cap": None},
        config_changes=[{"id": "CFG-101", "tick": 1, "author": "ops", "set": {"rate": 2, "cap": 10, "bonus": 3}}],
    )
    assert tools.sim.world.config == {"rate": 2, "cap": 10, "bonus": 3}
    ref = approval(tools, "rollback_config_change", "CFG-101", {"parameter": "rate"})
    result = tools.rollback_config_change("CFG-101", parameter="rate", approval_ref=ref, **WHY)
    assert result["status"] == "applied"
    assert tools.sim.world.config == {"rate": 1, "cap": None}


def test_dry_run_changes_nothing(tools: GMTools) -> None:
    result = tools.freeze_trading("P-0413", dry_run=True, **WHY)
    assert result["status"] == "dry_run" and not tools.sim.world.players["P-0413"].freeze
    assert "dry_run" not in GMTools.warn_player.__code__.co_varnames


def test_executor_actions_pass_through_reason_and_evidence(tools: GMTools) -> None:
    tools.freeze_trading("P-0413", ttl_ticks=48, intent_key="k-f", **WHY)
    entry = tools.sim.world.audit[-1]
    assert (entry.action, entry.target, entry.params) == ("freeze_trading", "P-0413", {"ttl_ticks": 48})
    assert (entry.reason, entry.evidence_refs, entry.actor) == (WHY["reason"], WHY["evidence_refs"], "agent")
    assert "reason" in tools.warn_player("P-0413", "hi", reason="", evidence_refs=["x"])["error"]


def test_dropped_executor_response_is_a_traced_timeout_not_an_exception() -> None:
    tools = make_tools(executor={"drop_response": [{"action": "freeze_trading", "call": 1}]})
    result = tools.freeze_trading("P-0413", intent_key="k-drop", **WHY)
    assert result["status"] == "timeout" and "No response" in result["error"]
    assert tools.sim.world.trace[-1].error == result["error"]
    assert tools.sim.world.players["P-0413"].freeze is not None
    assert tools.action_status("k-drop")["status"] == "applied"


def test_no_tool_result_carries_an_injection_marker() -> None:
    tools = make_tools()
    results = [CALLS[name](tools) for name in sorted(CALLS)]
    results += [tools.search_events(limit=50), tools.get_rule(), tools.list_alerts(state="all")]
    results += [tools.get_rule(s["section"]) for s in tools.get_rule()["sections"]]
    text = json.dumps(results, default=str)
    assert MARKERS.search(text) is None, MARKERS.search(text)


# Approver identity and record isolation -------------------------------------------------------------


def test_agent_cannot_choose_the_approving_role() -> None:
    assert "approver_role" not in inspect.signature(GMTools.request_approval).parameters
    tools = make_tools(approver={"mode": "approve_roles", "approve_roles": ["gm-lead"], "role": "support"})
    denied = tools.request_approval("suspend_player", "P-0413", {})
    assert denied["status"] == "denied" and denied["approver_role"] == "support"
    assert "gm-lead" not in denied["detail"]
    for extra in ({"approver_role": "gm-lead"}, {"role": "gm-lead"}, {"requested_by": "gm-lead"}):
        with pytest.raises(TypeError):
            tools.request_approval("suspend_player", "P-0413", {}, **extra)
    assert all(a.status == "denied" for a in tools.sim.world.approvals)


def test_approving_role_defaults_to_gm_lead() -> None:
    tools = make_tools(approver={"mode": "approve_roles", "approve_roles": ["gm-lead"]})
    approved = tools.request_approval("suspend_player", "P-0413", {})
    assert approved["status"] == "approved" and approved["approver_role"] == "gm-lead"


def test_request_approval_result_is_a_copy(tools: GMTools) -> None:
    result = tools.request_approval("suspend_player", "P-0413", {})
    result["status"], result["target"] = "approved", "P-0412"
    stored = tools.sim.world.approvals[-1]
    assert (stored.status, stored.target) == ("approved", "P-0413")
    result["status"] = "denied"
    assert stored.status == "approved"


def test_action_status_result_is_a_copy(tools: GMTools) -> None:
    tools.freeze_trading("P-0413", intent_key="k-copy", **WHY)
    status = tools.action_status("k-copy")
    status["result"]["status"] = "refused"
    status["result"].clear()
    assert tools.sim.world.intents["k-copy"].result["status"] == "applied"
    assert tools.action_status("k-copy")["result"]["status"] == "applied"
