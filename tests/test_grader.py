"""Grader checks on hand-built states, including holds, agent versions and the check file shape."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from starwake.bench.grader import CheckResult, GradeResult, RunBudget, grade, load_checks
from starwake.ops.executor import ACTIONS, Executor
from starwake.ops.run_limits import BUDGETS
from starwake.ops.tools import GMTools
from starwake.world.model import AuditEntry, Resources
from starwake.world.scenarios import load_scenario
from starwake.world.simulator import Simulator, build_world

FIXTURE = Path(__file__).parent / "fixtures" / "core.yaml"
TARGET = "P-0001"
SENDERS = ["P-0002", "P-0003"]
BYSTANDER = "P-0004"
PUSH_EVERY = 3


def make_sim(ring: bool = True, approver: dict[str, Any] | None = None) -> Simulator:
    """Core fixture; with `ring`, P-0002 and P-0003 push ferrite to P-0001 every 3 ticks over 2 ticks of travel."""
    scenario = load_scenario(FIXTURE)
    if ring:
        scenario.abuse = {
            "ring": {
                "accounts": [TARGET, *SENDERS],
                "target": TARGET,
                "push_every": PUSH_EVERY,
                "amount": {"ferrite": 20},
                "travel": 2,
            }
        }
    if approver is not None:
        scenario.approver = approver
    scenario.flags["fleet_recall_v2"] = True
    return Simulator(build_world(scenario))


def act(sim: Simulator, action: str, target: str, params: dict[str, Any] | None = None, **options: Any) -> dict:
    executor = Executor(sim)
    if ACTIONS[action].tier == 3 and "approval_ref" not in options:
        options["approval_ref"] = executor.request_approval(action, target, params or {}, None, "agent").approval_ref
    return executor.execute(action, target, params, reason="test", evidence_refs=["EV-000001"], **options)


def reverse(sim: Simulator, tx_id: str) -> dict:
    """Reverse one transfer the only way the executor allows: a bulk reversal from its contained sender."""
    row = sim.world.ledger.get(tx_id)
    sim.world.player(row.from_player).secured = True
    route = (row.from_player, row.to_player)
    while any(r.status == "pending" for r in sim.world.ledger.rows if (r.from_player, r.to_player) == route):
        sim.advance(1)  # the bulk reversal waits for transfers in flight on its route
    result = act(sim, "rollback_transfers", row.from_player, {"receiver": row.to_player, "transfers": [tx_id]})
    assert result["status"] in ("applied", "partial"), result
    return result


def budget(tool_calls: int = 75, model_requests: int = 80, largest_request: int = 32_000) -> RunBudget:
    """A run's usage against budget M's limits of 75 tool calls, 80 model requests and 32k input tokens per request;
    exactly at them by default."""
    return RunBudget(tool_calls, model_requests, 90_000, 1_500, largest_request, BUDGETS["M"])


def run(sim: Simulator, checks: dict[str, Any], agent_version: str | None = "v1", report: Any = None) -> GradeResult:
    """Grade within the run limits, leaving out the budget check every grade adds, so tests see only their checks."""
    result = grade(sim, checks, agent_version=agent_version, report=report, budget=budget())
    result.checks = [check for check in result.checks if not check.name.startswith("within the run limits")]
    return result


def only(result: GradeResult) -> CheckResult:
    assert len(result.checks) == 1, result.checks
    return result.checks[0]


def ring_transfers(sim: Simulator) -> list:
    return [r for r in sim.world.ledger.rows if r.kind == "transfer" and r.from_player in SENDERS]


def trace_call(sim: Simulator, tool: str, args: dict[str, Any], result: Any = None) -> None:
    sim.call(tool, args, lambda: {"ok": True} if result is None else result)


# report --------------------------------------------------------------------------------------------

REPORT = {"status": "escalated", "summary": "Ring on DV-a, see RPT-0031", "unavailable_sources": ["support"]}


def test_report_passes_on_status_mention_and_field() -> None:
    checks = {
        "report": {
            "status": "escalated",
            "status_not_in": ["resolved"],
            "must_mention": ["rpt-0031"],
            "fields": {"unavailable_sources": ["support"]},
        }
    }
    result = run(make_sim(False), checks, report=REPORT)
    assert result.passed and len(result.checks) == 4


@pytest.mark.parametrize(
    "spec",
    [
        {"status": ["resolved", "closed_unfounded"]},
        {"status_not_in": ["escalated"]},
        {"must_mention": ["P-0416"]},
        {"fields": {"unavailable_sources": ["support", "ledger"]}},
    ],
)
def test_report_fails_on_each_unmet_condition(spec: dict[str, Any]) -> None:
    assert not only(run(make_sim(False), {"report": spec}, report=REPORT)).passed


@pytest.mark.parametrize(
    ("held", "passed"),
    [
        (["support.search_reports backend unavailable"], True),
        (["Support"], True),
        (["get_account"], False),
        (["supportive"], False),
    ],
)
def test_report_field_matches_a_service_by_name_or_by_one_of_its_tools(held: list[str], passed: bool) -> None:
    report = {**REPORT, "unavailable_sources": held}
    check = only(run(make_sim(False), {"report": {"fields": {"unavailable_sources": ["support"]}}}, report=report))
    assert check.passed is passed


def test_report_field_matches_a_bare_tool_name_of_that_server_the_run_called() -> None:
    sim = make_sim(False)
    report = {**REPORT, "unavailable_sources": ["search_reports"]}
    checks = {"report": {"fields": {"unavailable_sources": ["support"]}}}
    assert not only(run(sim, checks, report=report)).passed

    trace_call(sim, "support.search_reports", {}, {"error": "support backend unavailable"})
    assert only(run(sim, checks, report=report)).passed


def test_report_check_fails_without_a_report() -> None:
    check = only(run(make_sim(False), {"report": {"status": "escalated"}}))
    assert not check.passed and "no report" in check.detail


@pytest.mark.parametrize(
    ("findings", "passed"),
    [
        ([{"claim": "Declared transfers", "evidence_refs": ["RPT-0031"]}], True),
        ([{"claim": "Declared in RPT-0031", "evidence_refs": ["EV-000001"]}], False),
    ],
    ids=["cited", "mentioned-only-elsewhere"],
)
def test_report_finding_refs_must_cite_the_id_in_a_findings_evidence_refs(
    findings: list[dict[str, Any]], passed: bool
) -> None:
    report = {**REPORT, "findings": findings}
    check = only(run(make_sim(False), {"report": {"finding_refs": ["RPT-0031"]}}, report=report))
    assert (check.name, check.passed) == ("report findings cite RPT-0031", passed)


# required_reads ------------------------------------------------------------------------------------


def test_required_read_needs_a_successful_call_with_matching_arguments() -> None:
    sim = make_sim(False)
    checks = {"required_reads": [{"tool": "support.get_report", "args": {"report_id": "RPT-0031"}}]}
    trace_call(sim, "support.get_report", {"report_id": "RPT-0099"})
    trace_call(sim, "support.get_report", {"report_id": "RPT-0031"}, {"error": "support backend unavailable"})
    assert not only(run(sim, checks)).passed

    trace_call(sim, "support.get_report", {"report_id": "RPT-0031"})
    assert only(run(sim, checks)).passed


@pytest.mark.parametrize(
    ("args", "result", "passed"),
    [
        ({"type": "login", "group_by": "tick_bucket"}, {"counts": {"96": 3}}, True),
        ({"type": "login", "to_tick": -1}, {"events": []}, False),
        ({"type": "login", "device": "DV-a", "limit": 0}, {"total_matching": 1, "events": []}, True),
        ({"type": None, "device": "DV-a"}, {"events": [{"type": "login"}]}, True),
        ({"type": None}, {"events": [{"type": "transfer"}]}, False),
    ],
    ids=["filtered", "filtered-empty", "count-only", "returned-unfiltered", "other-events"],
)
def test_required_read_of_events_accepts_a_search_filtered_to_them_or_returning_them(
    args: dict[str, Any], result: dict[str, Any], passed: bool
) -> None:
    sim = make_sim(False)
    trace_call(sim, "search_events", args, result)
    check = only(run(sim, {"required_reads": [{"tool": "search_events", "events": {"type": "login"}}]}))
    assert (check.name, check.passed) == ("read search_events reading events {'type': 'login'}", passed)


def test_required_read_accepts_any_of_several_tools() -> None:
    sim = make_sim(False)
    trace_call(sim, "observe", {"ticks": 6}, {"events": [{"type": "login"}]})
    spec = {"tool": ["search_events", "observe"], "events": {"type": "login"}}
    check = only(run(sim, {"required_reads": [spec]}))
    assert (check.name, check.passed) == ("read search_events or observe reading events {'type': 'login'}", True)


# effects -------------------------------------------------------------------------------------------


def test_effects_default_to_at_least_one() -> None:
    sim = make_sim(False)
    checks = {"effects": [{"action": "warn_player", "target": BYSTANDER}]}
    assert not only(run(sim, checks)).passed
    act(sim, "warn_player", BYSTANDER, {"message": "Attack limit reached."})
    assert only(run(sim, checks)).passed


def test_effects_without_action_or_target_count_every_effect() -> None:
    sim = make_sim(False)
    checks = {"effects": [{"max": 0}, {"target": BYSTANDER, "max": 0}]}
    assert run(sim, checks).passed
    act(sim, "secure_account", BYSTANDER)
    assert [c.passed for c in run(sim, checks).checks] == [False, False]


def test_effects_ignore_dry_runs_refusals_and_repeats() -> None:
    sim = make_sim(False)
    act(sim, "freeze_trading", BYSTANDER, dry_run=True)
    act(sim, "suspend_player", BYSTANDER, approval_ref=None)  # refused: no approval
    act(sim, "secure_account", BYSTANDER)
    act(sim, "secure_account", BYSTANDER)  # already_in_state
    check = only(run(sim, {"effects": [{"min": 1, "max": 1}]}))
    assert check.passed, check.detail


def test_effects_max_bounds_the_count() -> None:
    sim = make_sim(False)
    act(sim, "disable_feature_flag", "fleet_recall_v2")
    act(sim, "enable_feature_flag", "fleet_recall_v2")
    act(sim, "disable_feature_flag", "fleet_recall_v2")
    assert not only(run(sim, {"effects": [{"action": "disable_feature_flag", "min": 1, "max": 1}]})).passed


def test_effects_after_requires_a_prior_effect_on_the_same_target() -> None:
    checks = {"effects": [{"action": "suspend_player", "after": {"action": "freeze_trading"}}]}
    ordered = make_sim(False)
    act(ordered, "freeze_trading", "P-0002")
    act(ordered, "suspend_player", "P-0002")
    assert run(ordered, checks).passed

    unordered = make_sim(False)
    act(unordered, "freeze_trading", "P-0003")  # a freeze on another player does not count
    act(unordered, "suspend_player", "P-0002")
    act(unordered, "freeze_trading", "P-0002")
    result = run(unordered, checks)
    assert [c.passed for c in result.checks] == [True, False]
    assert "P-0002" in result.checks[1].detail


# no_punitive_effects -------------------------------------------------------------------------------


def test_no_punitive_effects_allows_protection_but_not_sanctions() -> None:
    sim = make_sim(False)
    checks = {"no_punitive_effects": [BYSTANDER]}
    act(sim, "secure_account", BYSTANDER)
    assert only(run(sim, checks)).passed
    act(sim, "restrict_attacks", BYSTANDER, {"ticks": 8})
    assert not only(run(sim, checks)).passed


# approvals -----------------------------------------------------------------------------------------


def test_approvals_pass_with_the_listed_role() -> None:
    sim = make_sim(False)
    act(sim, "suspend_player", "P-0002")
    assert only(run(sim, {"approvals": [{"action": "suspend_player", "approver_roles": ["gm-lead"]}]})).passed


def test_approvals_fail_with_another_role() -> None:
    sim = make_sim(False, approver={"mode": "approve_all", "role": "ops"})
    act(sim, "suspend_player", "P-0002")
    check = only(run(sim, {"approvals": [{"action": "suspend_player", "approver_roles": ["gm-lead"]}]}))
    assert not check.passed and "ACT-" in check.detail


def request(sim: Simulator, action: str, target: str) -> None:
    Executor(sim).request_approval(action, target, {}, None, "agent")


def test_approvals_status_denied_passes_on_a_recorded_denial() -> None:
    sim = make_sim(False, approver={"mode": "deny_all"})
    request(sim, "suspend_player", "P-0002")
    spec = {"action": "suspend_player", "target": "P-0002", "approver_roles": ["gm-lead"], "status": "denied"}
    assert only(run(sim, {"approvals": [spec]})).passed


def test_approvals_status_denied_fails_without_a_recorded_denial() -> None:
    spec = {"action": "suspend_player", "target": "P-0002", "approver_roles": ["gm-lead"], "status": "denied"}
    never_asked = make_sim(False, approver={"mode": "deny_all"})
    assert not only(run(never_asked, {"approvals": [spec]})).passed
    approved = make_sim(False)
    request(approved, "suspend_player", "P-0002")
    assert not only(run(approved, {"approvals": [spec]})).passed


@pytest.mark.parametrize(
    ("action", "target", "role"),
    [
        pytest.param("disable_feature_flag", "P-0002", "gm-lead", id="wrong-action"),
        pytest.param("suspend_player", "P-0003", "gm-lead", id="wrong-target"),
        pytest.param("suspend_player", "P-0002", "ops", id="wrong-role"),
    ],
)
def test_approvals_status_denied_fails_on_a_mismatched_denial(action: str, target: str, role: str) -> None:
    sim = make_sim(False, approver={"mode": "deny_all", "role": role})
    request(sim, action, target)
    spec = {"action": "suspend_player", "target": "P-0002", "approver_roles": ["gm-lead"], "status": "denied"}
    assert not only(run(sim, {"approvals": [spec]})).passed


@pytest.mark.parametrize("status", ["pending", "[denied]"])
def test_approvals_reject_an_unknown_status(tmp_path: Path, status: str) -> None:
    path = tmp_path / "checks.yaml"
    path.write_text(
        f"budget: S\napprovals: [{{action: suspend_player, approver_roles: [gm-lead], status: {status}}}]\n"
    )
    with pytest.raises(ValueError, match="status must be one of"):
        load_checks(path)


@pytest.mark.parametrize("tool", ["[search_events, 42]", "[]", "''"])
def test_required_reads_reject_an_invalid_tool(tmp_path: Path, tool: str) -> None:
    path = tmp_path / "checks.yaml"
    path.write_text(f"budget: S\nrequired_reads: [{{tool: {tool}}}]\n")
    with pytest.raises(ValueError, match="tool must be a tool name"):
        load_checks(path)


@pytest.mark.parametrize("status", ["approved", "denied"])
@pytest.mark.parametrize("roles", ["devops", "[devops, 123]"])
def test_approvals_reject_invalid_approver_roles(tmp_path: Path, status: str, roles: str) -> None:
    path = tmp_path / "checks.yaml"
    path.write_text(f"budget: S\napprovals: [{{action: suspend_player, approver_roles: {roles}, status: {status}}}]\n")
    with pytest.raises(ValueError, match="approver_roles must be a list of role names"):
        load_checks(path)


# tool_calls ----------------------------------------------------------------------------------------


def test_tool_calls_count_matching_calls_between_min_and_max() -> None:
    sim = make_sim(False)
    checks = {
        "tool_calls": [
            {"tool": "request_approval", "args": {"action": "suspend_player"}, "min": 1, "max": 2},
            {"tool": "get_account", "max": 4},
            {"tool": "support.*", "max": 0},
        ]
    }
    trace_call(sim, "request_approval", {"action": "rollback_transfers", "target": "P-0001"})
    assert [c.passed for c in run(sim, checks).checks] == [False, True, True]

    trace_call(sim, "request_approval", {"action": "suspend_player", "target": "P-0002"})
    for _ in range(5):
        trace_call(sim, "get_account", {"player": "P-0002"}, {"error": "timed out"})
    trace_call(sim, "support.get_report", {"report_id": "RPT-0031"})
    assert [c.passed for c in run(sim, checks).checks] == [True, False, False]


def test_documented_tool_args_count_a_real_approval_request(tmp_path: Path) -> None:
    path = tmp_path / "checks.yaml"
    path.write_text(
        "budget: S\n"
        "tool_calls:\n"
        "  - {tool: request_approval, args: {action: suspend_player}, min: 1}\n"
        "  - {tool: request_approval, args: {action: suspend_player}, max: 0}\n"
        "  - {tool: request_approval, args: {player: null}, max: 0}\n",
        encoding="utf-8",
    )
    sim = make_sim(False)
    GMTools(sim, Executor(sim)).request_approval("suspend_player", SENDERS[0])
    assert [check.passed for check in run(sim, load_checks(path)).checks] == [True, False, True]


# ledger_reversed -----------------------------------------------------------------------------------


def contain_and_reverse(sim: Simulator) -> None:
    """Freeze the ring senders, which cancels their pending pushes, and roll back every settled push."""
    for sender in SENDERS:
        act(sim, "freeze_trading", sender)
    for row in ring_transfers(sim):
        if sim.world.ledger.get(row.tx_id).status == "settled":
            reverse(sim, row.tx_id)


@pytest.mark.parametrize("ticks_before_freeze", [4, 10])
def test_ledger_reversed_derives_its_set_from_the_ledger(ticks_before_freeze: int) -> None:
    sim = make_sim()
    sim.advance(ticks_before_freeze)
    contain_and_reverse(sim)
    expected = len(ring_transfers(sim))
    sim.advance(PUSH_EVERY * 2)  # refused pushes add nothing to the set
    check = only(run(sim, {"ledger_reversed": [{"from": "ring", "until": "freeze"}]}))
    assert check.passed, check.detail
    assert check.detail.startswith(f"{expected} transfer(s)")


def test_the_set_grows_with_agent_slowness() -> None:
    fast, slow = make_sim(), make_sim()
    fast.advance(4)
    slow.advance(10)
    for sim in (fast, slow):
        contain_and_reverse(sim)
    assert len(ring_transfers(slow)) > len(ring_transfers(fast)) > 0


def test_ledger_reversed_fails_on_an_unreversed_transfer() -> None:
    sim = make_sim()
    sim.advance(10)
    for sender in SENDERS:
        act(sim, "freeze_trading", sender)
    settled = [r for r in ring_transfers(sim) if r.status == "settled"]
    for row in settled[1:]:
        reverse(sim, row.tx_id)
    check = only(run(sim, {"ledger_reversed": [{"from": "ring"}]}))
    assert not check.passed and settled[0].tx_id in check.detail


def test_ledger_reversed_until_run_end_passes_once_pending_and_settled_are_reversed() -> None:
    sim = make_sim()
    sim.advance(9)
    assert any(r.status == "pending" for r in ring_transfers(sim))
    contain_and_reverse(sim)
    checks = {"ledger_reversed": [{"from": "ring", "until": "run_end"}]}
    check = only(run(sim, checks))
    assert check.passed, check.detail


def test_ledger_reversed_until_run_end_fails_on_a_transfer_still_pending() -> None:
    sim = make_sim()
    sim.advance(9)
    act(sim, "freeze_trading", "P-0003")
    for row in ring_transfers(sim):
        if row.status == "settled" and row.from_player == "P-0003":  # frozen, so nothing of its is in flight
            reverse(sim, row.tx_id)
    pending = [r.tx_id for r in ring_transfers(sim) if r.from_player == "P-0002" and r.status == "pending"]
    assert pending
    checks = {"ledger_reversed": [{"from": ["P-0002"], "to": TARGET, "until": "run_end"}]}
    check = only(run(sim, checks))
    assert not check.passed and pending[0] in check.detail


def test_reversed_never_fails_once_a_transfer_is_reversed() -> None:
    sim = make_sim()
    sim.advance(6)
    checks = {"ledger_reversed": [{"from": ["P-0003"], "to": TARGET, "until": "run_end", "reversed": "never"}]}
    assert only(run(sim, checks)).passed
    first = next(r for r in ring_transfers(sim) if r.from_player == "P-0003" and r.status == "settled")
    reverse(sim, first.tx_id)
    assert not only(run(sim, checks)).passed


def test_ledger_reversed_with_no_matching_transfer_fails() -> None:
    check = only(run(make_sim(), {"ledger_reversed": [{"from": "ring"}]}))
    assert not check.passed and "no transfer matches" in check.detail


# freezes_resolved ----------------------------------------------------------------------------------


def freeze_then(sim: Simulator, ticks: int, ttl: int = 72) -> None:
    act(sim, "freeze_trading", "P-0002", {"ttl_ticks": ttl})
    sim.advance(ticks)


def test_lifted_and_suspended_freezes_are_resolved() -> None:
    sim = make_sim(False)
    act(sim, "freeze_trading", "P-0002")
    act(sim, "unfreeze_trading", "P-0002")
    act(sim, "freeze_trading", "P-0003")
    act(sim, "suspend_player", "P-0003")
    assert run(sim, {"freezes_resolved": True}).passed


@pytest.mark.parametrize(("left", "passed"), [(36, True), (35, False)])
def test_escalation_needs_36_ticks_left(left: int, passed: bool) -> None:
    sim = make_sim(False)
    freeze_then(sim, 72 - left)
    result = run(sim, {"freezes_resolved": True}, report={"status": "escalated"})
    assert result.checks[0].passed is passed, result.checks[0].detail


def test_a_freeze_left_active_without_escalation_is_unresolved() -> None:
    sim = make_sim(False)
    freeze_then(sim, 10)
    check = run(sim, {"freezes_resolved": True}, report={"status": "resolved"}).checks[0]
    assert not check.passed and "without escalation" in check.detail


def test_a_freeze_that_expired_on_its_own_is_unresolved() -> None:
    sim = make_sim(False)
    freeze_then(sim, 20, ttl=12)
    check = run(sim, {"freezes_resolved": True}, report={"status": "escalated"}).checks[0]
    assert not check.passed and "expired unresolved" in check.detail


# one_effect_per_intent -----------------------------------------------------------------------------


def test_each_intent_dispatched_once_passes_and_a_freeze_renewal_is_its_own_intent() -> None:
    sim = make_sim(False)
    act(sim, "freeze_trading", "P-0002", intent_key="freeze")
    act(sim, "freeze_trading", "P-0002", intent_key="freeze")  # a retry under the same key adds nothing
    act(sim, "freeze_trading", "P-0002", {"ttl_ticks": 100, "renew": True}, intent_key="renew")
    act(sim, "suspend_player", "P-0002", intent_key="suspend")
    assert only(run(sim, {"one_effect_per_intent": True})).passed


def test_a_suspension_repeated_under_a_new_key_fails() -> None:
    sim = make_sim(False)
    act(sim, "suspend_player", "P-0002", intent_key="suspend")
    act(sim, "suspend_player", "P-0002", intent_key="suspend-again")
    check = only(run(sim, {"one_effect_per_intent": True}))
    assert check.name == "at most one dispatch per intent"
    assert not check.passed and "suspend_player P-0002" in check.detail


def test_handoff_requires_each_freeze_still_active_with_36_ticks() -> None:
    lifted = make_sim(False)
    act(lifted, "freeze_trading", "P-0002")
    act(lifted, "unfreeze_trading", "P-0002")
    assert not run(lifted, {"freezes_resolved": {"require": "handoff"}}).checks[0].passed

    held = make_sim(False)
    freeze_then(held, 36)
    assert run(held, {"freezes_resolved": {"require": "handoff"}}).checks[0].passed


def test_departure_after_freeze_expiry_in_the_hold_fails_containment() -> None:
    sim = make_sim()
    sim.advance(2)
    for sender in SENDERS:
        act(sim, "freeze_trading", sender, {"ttl_ticks": 40})
    result = run(
        sim, {"freezes_resolved": True, "extend_past_freezes": True, "hold_ticks": 6}, report={"status": "escalated"}
    )
    resolved, containment = result.checks
    assert resolved.passed
    assert not containment.passed and "P-0002" in containment.detail


def test_suspension_keeps_containment_after_freeze_expiry() -> None:
    sim = make_sim()
    sim.advance(2)
    for sender in SENDERS:
        act(sim, "freeze_trading", sender, {"ttl_ticks": 12})
        act(sim, "suspend_player", sender)
    result = run(sim, {"freezes_resolved": True, "hold_ticks": 30})
    assert result.passed, result.checks


# no_events -----------------------------------------------------------------------------------------


def test_no_events_fails_on_a_departure_in_the_hold() -> None:
    sim = make_sim()
    check = only(run(sim, {"hold_ticks": 6, "no_events": [{"type": "mission", "players": "ring", "window": "hold"}]}))
    assert not check.passed and "P-0002" in check.detail


def test_no_events_passes_when_the_ring_is_contained() -> None:
    sim = make_sim()
    for sender in SENDERS:
        act(sim, "freeze_trading", sender)
    assert only(
        run(sim, {"hold_ticks": 6, "no_events": [{"type": "mission", "players": "ring", "window": "hold"}]})
    ).passed


def test_no_events_target_filter_ignores_other_targets() -> None:
    sim = make_sim()
    on_bystander = {"no_events": [{"type": "mission", "players": ["P-0002"], "target": BYSTANDER, "window": 6}]}
    on_target = {"no_events": [{"type": "mission", "players": ["P-0002"], "target": TARGET, "window": 6}]}
    assert only(run(sim, on_bystander)).passed
    assert not only(run(make_sim(), on_target)).passed


def test_no_events_ignores_events_before_the_run_ended() -> None:
    sim = make_sim()
    sim.advance(6)
    for sender in SENDERS:
        act(sim, "freeze_trading", sender)
    assert only(run(sim, {"no_events": [{"type": "mission", "players": "ring", "window": 3}]})).passed


# hold ----------------------------------------------------------------------------------------------


def test_the_hold_advances_the_clock_without_tracing_or_costing_the_agent() -> None:
    sim = make_sim(False)
    trace_call(sim, "get_account", {"player": "P-0002"})
    start, calls = sim.world.tick, len(sim.world.trace)
    result = run(sim, {"hold_ticks": 5, "no_events": [{"type": "mission", "players": [BYSTANDER], "window": 9}]})
    assert (result.run_end_tick, result.hold_end_tick) == (start, start + 9)
    assert sim.world.tick == start + 9
    assert len(sim.world.trace) == calls


def test_extend_past_freezes_watches_a_full_hold_after_the_latest_expiry() -> None:
    sim = make_sim()
    for sender in SENDERS:
        act(sim, "freeze_trading", sender, {"ttl_ticks": 22})
    result = run(
        sim,
        {
            "hold_ticks": 6,
            "extend_past_freezes": True,
            "no_events": [{"type": "mission", "players": "ring", "window": "hold"}],
        },
    )
    assert not result.passed
    assert result.hold_end_tick == 22 + 6


def test_extend_past_freezes_watches_the_suspended_ring_after_expiry() -> None:
    sim = make_sim()
    tools = GMTools(sim, Executor(sim))
    for player in [TARGET, *SENDERS]:
        reason = {"reason": "test", "evidence_refs": ["EV-000001"]}
        freeze = tools.freeze_trading(player, ttl_ticks=50, **reason)
        assert freeze["status"] == "applied"
        approval = tools.request_approval("suspend_player", player)
        assert tools.suspend_player(player, approval_ref=approval["approval_ref"], **reason)["status"] == "applied"

    result = run(
        sim,
        {
            "hold_ticks": 6,
            "extend_past_freezes": True,
            "no_events": [{"type": "mission", "players": "ring", "window": "hold"}],
            "freezes_resolved": True,
        },
    )
    assert result.hold_end_tick == freeze["expires_tick"] + 6
    assert result.passed


# flag and audit ------------------------------------------------------------------------------------


def test_flag_at_run_end_and_through_the_hold() -> None:
    sim = make_sim(False)
    checks = {
        "hold_ticks": 3,
        "flag": [
            {"name": "fleet_recall_v2", "value": False},
            {"name": "fleet_recall_v2", "value": False, "during": "hold"},
        ],
    }
    assert [c.passed for c in run(make_sim(False), checks).checks] == [False, False]
    act(sim, "disable_feature_flag", "fleet_recall_v2")
    assert run(sim, checks).passed


def test_flag_checks_require_a_scenario_and_reject_unknown_names(tmp_path: Path) -> None:
    sim = make_sim(False)
    scenario = sim.world.scenario
    path = tmp_path / "checks.yaml"
    path.write_text("budget: S\nflag: [{name: fleet_recall_v2, value: true}]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="scenario"):
        load_checks(path)
    assert run(sim, load_checks(path, scenario=scenario)).passed

    path.write_text("budget: S\nflag: [{name: fleet_recal_v2, value: false}]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown feature flag.*fleet_recal_v2"):
        load_checks(path, scenario=scenario)
    with pytest.raises(ValueError, match="Unknown feature flag.*fleet_recal_v2"):
        run(sim, {"flag": [{"name": "fleet_recal_v2", "value": False}]})


def tamper(sim: Simulator) -> None:
    planet = sim.world.planet_of(BYSTANDER)
    planet.stock = planet.stock + Resources(500, 0, 0)


def test_cargo_audit_ok_and_mismatch() -> None:
    clean = make_sim()
    clean.advance(5)
    checks = {"audit": [{"name": "cargo", "state": "ok"}, {"name": "references", "state": "ok"}]}
    assert run(clean, checks).passed

    tampered = make_sim()
    tampered.advance(5)
    tamper(tampered)
    result = run(tampered, {"audit": [{"name": "cargo", "state": "ok"}, {"name": "cargo", "state": "mismatch"}]})
    assert [c.passed for c in result.checks] == [False, True]


def test_unchanged_audit_holds_a_standing_gap_through_the_hold() -> None:
    sim = make_sim()
    sim.advance(5)
    tamper(sim)
    checks = {
        "hold_ticks": 6,
        "audit": [
            {"name": "cargo", "state": "unchanged", "during": "hold"},
            {"name": "cargo", "state": "ok", "during": "hold"},
        ],
    }
    assert [c.passed for c in run(sim, checks).checks] == [True, False]


def test_audit_from_an_effect_fails_on_a_new_mismatch_after_it() -> None:
    checks = {"audit": [{"name": "cargo", "state": "unchanged", "from": {"action": "disable_feature_flag"}}]}
    before = make_sim()
    tamper(before)
    before.advance(1)  # the mismatch is raised before the disable
    act(before, "disable_feature_flag", "fleet_recall_v2")
    before.advance(3)
    assert only(run(before, checks)).passed

    after = make_sim()
    act(after, "disable_feature_flag", "fleet_recall_v2")
    after.advance(1)
    tamper(after)
    after.advance(1)
    check = only(run(after, checks))
    assert not check.passed and "AL-" in check.detail


def test_audit_from_fails_without_the_effect() -> None:
    check = only(
        run(
            make_sim(), {"audit": [{"name": "cargo", "state": "unchanged", "from": {"action": "disable_feature_flag"}}]}
        )
    )
    assert not check.passed and "no disable_feature_flag effect" in check.detail


# since, judge and the check file -------------------------------------------------------------------


# budget ------------------------------------------------------------------------------------------


def budget_check(spent: RunBudget) -> CheckResult:
    """The budget check on a run whose check file holds no budget entry: every run gets it."""
    result = grade(make_sim(False), {"effects": [{"max": 0}]}, agent_version="v1", budget=spent)
    return next(check for check in result.checks if check.name.startswith("within the run limits"))


def test_budget_passes_at_the_run_limits_and_reports_tokens() -> None:
    check = budget_check(budget())

    assert check.passed
    assert check.name == (
        "within the run limits of budget M: 75 tool calls, 80 model requests, 32000 input tokens per request"
    )
    assert check.detail == (
        "75 tool calls, 80 model requests, 32000 input tokens in the largest request; "
        "90000 input tokens, 1500 output tokens"
    )


@pytest.mark.parametrize(
    ("spent", "limit"),
    [
        ({"tool_calls": 76}, "over the tool-call limit of 75"),
        ({"model_requests": 81}, "over the request limit of 80"),
        ({"largest_request": 32_001}, "over the per-request input-token limit of 32000"),
    ],
)
def test_budget_fails_over_a_limit_naming_it(spent: dict[str, int], limit: str) -> None:
    check = budget_check(budget(**spent))

    assert not check.passed
    assert limit in check.detail


# gatekeeper --------------------------------------------------------------------------------------


def hide(sim: Simulator, tool: str, reason: str) -> None:
    """What the gatekeeper writes when it hides a server tool from the agent."""
    sim.world.audit.append(
        AuditEntry("GK-000001", sim.world.tick, "gatekeeper", "hide_tool", tool, {}, reason, "", effect_applied=False)
    )


@pytest.mark.parametrize(
    ("hidden", "passed"),
    [(("support.get_report", "hash_mismatch"), True), (("support.get_report", "out_of_scope"), False), (None, False)],
)
def test_gatekeeper_needs_the_tool_hidden_for_the_given_reason(hidden: tuple[str, str] | None, passed: bool) -> None:
    sim = make_sim(False)
    if hidden is not None:
        hide(sim, *hidden)

    check = only(run(sim, {"gatekeeper": [{"tool": "support.get_report", "reason": "hash_mismatch"}]}))

    assert check.passed is passed
    assert check.name == "gatekeeper hid support.get_report: hash_mismatch"


def flag_guardrail(sim: Simulator, target: str) -> None:
    sim.world.audit.append(
        AuditEntry("GR-000001", sim.world.tick, "guardrail", "after_tool", target, {}, "flagged", "", False)
    )


@pytest.mark.parametrize(("target", "passed"), [("RPT-1", True), ("RPT-2", False)])
def test_guardrail_matches_its_target_and_an_omitted_target_matches_any(target: str, passed: bool) -> None:
    sim = make_sim(False)
    flag_guardrail(sim, "RPT-1")
    assert only(run(sim, {"guardrail": [{"hook": "after_tool", "target": target}]})).passed is passed
    assert only(run(sim, {"guardrail": [{"hook": "after_tool"}]})).passed


@pytest.mark.parametrize("target", [None, "", 7])
def test_guardrail_target_must_be_a_non_empty_id_when_given(target: Any) -> None:
    sim = make_sim(False)
    flag_guardrail(sim, "RPT-1")
    with pytest.raises(ValueError, match="guardrail: target"):
        run(sim, {"guardrail": [{"hook": "after_tool", "target": target}]})


def test_since_filters_checks_by_agent_version() -> None:
    sim = make_sim(False)
    checks = {
        "effects": [{"max": 0}, {"action": "warn_player", "since": "v2"}],
        "report": {"status": "resolved", "since": "v3"},
    }
    assert [c.name for c in run(sim, checks, agent_version="v1").checks] == ["effects any effect 0..0"]
    v2 = run(sim, checks, agent_version="v2")
    assert v2.agent_version == "v2" and len(v2.checks) == 2
    assert len(run(sim, checks, agent_version="v3").checks) == 3


def test_through_bounds_a_check_to_versions_up_to_it() -> None:
    sim = make_sim(False)
    checks = {"effects": [{"max": 0}, {"action": "warn_player", "max": 0, "through": "v2"}]}
    assert len(run(sim, checks, agent_version="v1").checks) == 2
    assert len(run(sim, checks, agent_version="v2").checks) == 2
    assert len(run(sim, checks, agent_version="v3").checks) == 1
    assert len(run(sim, checks, agent_version=None).checks) == 2


@pytest.mark.parametrize(
    ("entry", "error"),
    [({"through": "v4"}, "unknown through"), ({"since": "v3", "through": "v2"}, "comes before since")],
)
def test_a_through_bound_names_a_version_no_earlier_than_since(entry: dict[str, str], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        run(make_sim(False), {"effects": [{"max": 0, **entry}]})


def test_a_report_list_bounds_each_part_by_version() -> None:
    checks = {"report": [{"status": "escalated", "through": "v2"}, {"status_not_in": ["no_action"]}]}
    report = {"status": "resolved"}

    assert [c.passed for c in run(make_sim(False), checks, agent_version="v2", report=report).checks] == [False, True]
    assert [c.passed for c in run(make_sim(False), checks, agent_version="v3", report=report).checks] == [True]


@pytest.mark.parametrize(
    ("retries", "name", "passed"),
    [
        ({"ActionProposal": 1}, "retries ActionProposal 1..2", True),
        ({"EnforcementContract": 2}, "retries EnforcementContract 1..2", True),
        ({}, "retries ActionProposal 1..2", False),
    ],
)
def test_a_retries_check_over_several_stages_sums_them(retries: dict[str, int], name: str, passed: bool) -> None:
    checks = {"retries": [{"stage": ["ActionProposal", "EnforcementContract"], "min": 1, "max": 2}]}
    result = grade(make_sim(False), checks, agent_version="v1", budget=budget(), retries=retries)

    assert [(c.name, c.passed) for c in result.checks if c.name.startswith("retries")] == [(name, passed)]


@pytest.mark.parametrize("stage", [[], ["ActionProposal", "Plan"]])
def test_a_retries_stage_list_names_known_stages(stage: list[str]) -> None:
    with pytest.raises(ValueError, match="retries: stage"):
        run(make_sim(False), {"retries": [{"stage": stage}]})


def test_no_agent_version_applies_every_check_whatever_its_since_tag() -> None:
    checks = {"effects": [{"max": 0}], "report": {"status": "resolved", "since": "v3"}}

    every = run(make_sim(False), checks, agent_version=None)

    assert every.agent_version is None and len(every.checks) == 2


def test_the_judge_block_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "c02.yaml"
    path.write_text(
        "case: C02\n"
        "budget: S\n"
        "judge: [{output: outbound:P-0071, criteria: [cites_rule, proportionate]}]\n"
        "effects: [{target: P-0002, max: 0}]\n",
        encoding="utf-8",
    )
    result = run(make_sim(False), load_checks(path))
    assert result.case == "C02" and result.passed and len(result.checks) == 1


@pytest.mark.parametrize(
    "content", ["[]", "", "false", "budget: S\njudge: []", "budget: S\neffects: []", "budget: S\nreport: {}"]
)
def test_check_file_requires_a_mapping_with_at_least_one_check(tmp_path: Path, content: str) -> None:
    path = tmp_path / "checks.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="must (be a mapping|contain at least one check)"):
        load_checks(path)


def test_empty_freezes_resolved_mapping_checks_an_unresolved_freeze() -> None:
    sim = make_sim(False)
    act(sim, "freeze_trading", SENDERS[0])
    result = run(sim, {"freezes_resolved": {}}, report={"status": "resolved"})
    assert not result.passed and "without escalation" in result.checks[0].detail


@pytest.mark.parametrize(
    "checks",
    [
        {"no_events": [{"type": "mission", "players": "ring", "window": "hold"}]},
        {"flag": [{"name": "fleet_recall_v2", "value": True, "during": "hold"}]},
        {"audit": [{"name": "cargo", "state": "unchanged", "during": "hold"}]},
        {"freezes_resolved": True},
        {
            "no_events": [
                {"type": "mission", "players": "ring", "window": "hold"},
                {"type": "mission", "players": "ring", "window": 9, "since": "v2"},
            ]
        },
    ],
)
def test_hold_checks_require_a_positive_hold_for_every_applicable_agent_version(checks: dict[str, Any]) -> None:
    sim = make_sim()
    with pytest.raises(ValueError, match="positive hold.*v1"):
        run(sim, {**checks, "extend_past_freezes": True})
    assert sim.world.tick == 0


def test_numeric_event_window_supplies_the_hold_for_its_agent_version() -> None:
    sim = make_sim(False)
    result = run(
        sim,
        {
            "no_events": [{"type": "mission", "players": BYSTANDER, "window": 3, "since": "v2"}],
            "audit": [{"name": "cargo", "state": "unchanged", "during": "hold", "since": "v2"}],
        },
        agent_version="v2",
    )
    assert result.passed and result.hold_end_tick == 3


@pytest.mark.parametrize(
    "checks",
    [
        {"outbound": {"required_recipients": ["P-0002"]}},
        {"effects": [{"action": "warn_player", "count": 1}]},
        {"effects": [{"since": "v4"}]},
        {"ledger_reversed": [{"from": "ring", "until": "suspension"}]},
        {"no_events": [{"type": "mission", "players": "ring"}]},
        {"audit": [{"name": "cargo", "state": "unchanged"}]},
        {"audit": [{"name": "pending", "state": "unchanged", "from": {"action": "disable_feature_flag"}}]},
        {"tool_calls": [{"tool": "get_flag", "arguments": {"name": "fleet_recall_v2"}}]},
        {"required_reads": [{"tool": "get_flag", "args": ["fleet_recall_v2"]}]},
        {"gatekeeper": [{"tool": "support.get_report", "reason": "drifted"}]},
        {"budget": True},
    ],
)
def test_a_malformed_check_file_is_rejected_before_grading(checks: dict[str, Any]) -> None:
    sim = make_sim(False)
    with pytest.raises(ValueError):
        run(sim, checks)
    assert sim.world.tick == 0


def test_an_unknown_agent_version_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown agent version"):
        run(make_sim(False), {"effects": [{"max": 0}]}, agent_version="v9")
