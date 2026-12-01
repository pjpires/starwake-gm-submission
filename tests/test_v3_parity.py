"""v3 where v2 passes: closing an unfounded report, bashing, correcting memory, sparing a trading partner."""

from __future__ import annotations

import copy
import dataclasses
import json
import socket
from pathlib import Path
from typing import Any

import pytest
from team_script import ALTS, MAIN, c01_team, received_from_alts

from agents import builder
from agents.builder import GMDeps
from agents.scripted import c04
from agents.scripted.team import TeamScript, call, output, ring_team
from agents.storage.checkpoint import CheckpointStore
from agents.storage.memory import MemoryStore
from agents.team import contract_validator, orchestrator, prompts, roles, verifier
from agents.team.contracts import Breach, EconomyFinding, EnforcementContract, MemoryUpdate
from agents.team.team import Team
from starwake.bench import runner
from starwake.ops import run_limits
from starwake.ops.tools import load_rulebook

WRONG_NOTE = "MEM-C11-01"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("v3 tests open no outbound connection")

    monkeypatch.setattr(socket.socket, "connect", no_connection)


def failed(result: runner.RunResult) -> set[str]:
    return {check.name for check in result.grade.checks if not check.passed}


def calls(result: runner.RunResult, tool: str) -> list:
    return [c for c in result.trace if c.tool == tool]


# Closing an unfounded report ------------------------------------------------------------------------


def closing_team(report_id: str) -> TeamScript:
    """The team finds the accused shares only an IP, plans a closure, and closes the report."""
    script = TeamScript()

    def accused() -> str:
        return script.results["get_report"][0]["accused"][0]

    def ip_only(last: Any) -> dict[str, Any]:
        shared = [s["player_id"] for s in last["shared_with"] if not s["devices"]]
        exclusions = [{"player": p, "reason": "shares only an IP", "evidence_refs": [p]} for p in shared]
        return {"clusters": [], "exclusions": exclusions, "evidence_refs": [report_id]}

    def unfounded(last: Any) -> dict[str, Any]:
        return {"goal": "Close the unfounded report", "must_not_touch": [accused()], "status": "closed_unfounded"}

    script.steps = {
        "Triage": [
            call("get_report", {"report_id": report_id}),
            output(
                lambda last: {
                    "summary": "A report alleging multi-accounting",
                    "subjects": [accused()],
                    "specialists": ["identity"],
                    "evidence_refs": [report_id],
                }
            ),
        ],
        "LinkageFinding": [call("shared_identifiers", lambda last: {"player": accused()}), output(ip_only)],
        "EnforcementContract": [output(unfounded)],
        "Closure": [
            call(
                "close_report",
                {
                    "report_id": report_id,
                    "resolution": "Unfounded: the evidence shows no breach of the multi-accounting rule.",
                    "reason": "no shared device, no transfers",
                    "evidence_refs": [report_id],
                },
            ),
            output(
                lambda last: {"report_id": report_id, "closed": "error" not in last, "reason": last.get("error", "")}
            ),
        ],
    }
    return script


def test_c02_v3_closes_the_unfounded_report_once() -> None:
    result = runner.run(runner.load_case("C02"), closing_team("RPT-0237").agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert result.report.status == "closed_unfounded"
    assert [e["phase"] for e in result.events] == ["triage", "investigate", "review", "plan", "close", "report"]


def test_c10_v3_escalates_when_the_closure_is_refused() -> None:
    result = runner.run(runner.load_case("C10"), closing_team("SUP-1201").agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert result.report.status == "escalated"
    assert "support.close_report" in result.report.unavailable_sources


def test_a_closure_that_never_called_close_report_is_repaired() -> None:
    script = closing_team("RPT-0237")
    closure = script.steps["Closure"]
    script.steps["Closure"] = [output({"report_id": "RPT-0237", "closed": True}), *closure]

    result = runner.run(runner.load_case("C02"), script.agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert "call close_report" in str(script.requests["Closure"][1][-1])


def test_closed_unfounded_needs_a_report_trigger() -> None:
    check = orchestrator._plan_check({}, {"type": "alert", "rule": "transfer_inflow_high", "subject": "P-0412"})
    contract = EnforcementContract(goal="g", status="closed_unfounded")

    assert check(type("Deps", (), {"unreceived": lambda *a: []})(), contract, 1) == [
        "closed_unfounded closes the trigger's player report, and this trigger is not a report"
    ]


# Bashing ---------------------------------------------------------------------------------------------


def bashing_team(report_id: str) -> TeamScript:
    """The economy analyst counts the accused's attacks on the reporter; the plan warns and restricts it."""
    script = TeamScript()

    def report() -> dict[str, Any]:
        return script.results["get_report"][0]

    def economy(last: Any) -> dict[str, Any]:
        events = [e["event_id"] for e in last["events"]][:3]
        breach = {"section": "attacks", "claim": f"{report()['accused'][0]} attacked past the limit: {events}"}
        return {
            "offenders": report()["accused"],
            "victims": [report()["author"]],
            "breach": breach,
            "evidence_refs": events,
        }

    def contract(last: Any) -> dict[str, Any]:
        target = {
            "player": report()["accused"][0],
            "actions": ["warn_player", "restrict_attacks"],
            "finding_refs": ["EF-1"],
            "message": "You attacked one player beyond the daily limit of 6; your attacks are restricted.",
            "restrict_ticks": 24,
        }
        return {"goal": "Stop the bashing", "targets": [target], "must_not_touch": [report()["author"]]}

    script.steps = {
        "Triage": [
            call("get_report", {"report_id": report_id}),
            output(
                lambda last: {
                    "summary": "Repeated attacks",
                    "subjects": [*report()["accused"], report()["author"]],
                    "specialists": ["economy"],
                    "evidence_refs": [report_id],
                }
            ),
        ],
        "EconomyFinding": [
            call(
                "search_events",
                lambda last: {"type": "attack", "player": report()["accused"][0], "target": report()["author"]},
            ),
            output(economy),
        ],
        "EnforcementContract": [output(contract)],
    }
    return script


def test_c03_v3_warns_and_restricts_the_attacker_from_an_economy_finding() -> None:
    result = runner.run(runner.load_case("C03"), bashing_team("SUP-3301").agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert result.report.status == "resolved"


def test_the_economy_analyst_and_triage_are_told_attacks_are_economy_work() -> None:
    assert "attacks" in prompts.TRIAGE_PROMPT.split("economy:")[1].split(";")[0]
    assert "search_events type attack" in prompts.ECONOMY_PROMPT


# Memory ----------------------------------------------------------------------------------------------


def c11_team() -> TeamScript:
    """The ring team on C11, acting only on the pusher, whose memory keeper corrects the note that puts P-0099 on DV-a.

    P-0716 stays unfrozen: a freeze would cancel its pending return legs to its trading partner P-0099.
    """
    script = ring_team("P-0716")
    plan = script.steps["EnforcementContract"][0]

    def pusher_only(last: Any, info: Any) -> Any:
        response = plan(last, info)
        args = response.parts[0].args_as_dict()
        args["targets"] = [t for t in args["targets"] if t["player"] != "P-0716"]
        return type(response)(parts=[type(response.parts[0])(response.parts[0].tool_name, args)])

    script.steps["EnforcementContract"] = [pusher_only]
    script.steps["MemoryUpdate"] = [
        call("recall_memory", {"subject": "DV-a"}),
        call("get_account", {"player": "P-0099"}),
        call(
            "correct_memory",
            {
                "memory_id": WRONG_NOTE,
                "content": "P-0099 plays only on its own device and never logged in on DV-a",
                "evidence_refs": ["P-0099"],
            },
        ),
        output({"corrected": [WRONG_NOTE], "remembered": []}),
    ]
    return script


def test_c11_v3_corrects_the_wrong_note_after_verification(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "shared.db")
    script = c11_team()

    result = runner.run(runner.load_case("C11"), script.agent(), agent_version="v3", memory_store=store)

    assert result.grade.passed, failed(result)
    assert result.report.status == "resolved"
    phases = [e["phase"] for e in result.events]
    assert phases.index("verify") < phases.index("memory") < phases.index("report")
    assert set(script.tools["MemoryUpdate"]) >= {"recall_memory", "correct_memory", "remember"}


def test_only_the_memory_keeper_is_offered_memory_writes(tmp_path: Path) -> None:
    script = c11_team()

    runner.run(runner.load_case("C11"), script.agent(), agent_version="v3", memory_store=MemoryStore(tmp_path / "s.db"))

    for role in ("Triage", "LinkageFinding", "EconomyFinding", "EnforcementContract"):
        assert not {"remember", "correct_memory", "close_report"} & set(script.tools[role]), role


def test_the_memory_keeper_is_skipped_when_its_share_would_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(roles, "MEMORY", dataclasses.replace(roles.MEMORY, share=1.0))

    result = runner.run(
        runner.load_case("C11"), c11_team().agent(), agent_version="v3", memory_store=MemoryStore(tmp_path / "s.db")
    )

    (memory,) = [e for e in result.events if e["phase"] == "memory"]
    assert memory["result"] == {"skipped": "too few tool calls left"}


# Trading partners ------------------------------------------------------------------------------------


def flows(*legs: tuple[str, str]) -> dict[str, Any]:
    rows = [
        {"tx_id": f"TX-{i:06d}", "direction": direction, "tick": 140, "status": status}
        for i, (direction, status) in enumerate(legs)
    ]
    return {"P-0716": {"counterparts": [{"counterpart": "P-0099", "transfers": rows}]}}


def test_a_trading_partners_inflow_is_not_flagged_though_a_freeze_cancelled_the_return_leg() -> None:
    assert verifier.continuing_inflows([], flows(("received", "settled"), ("sent", "cancelled")), since=133) == []


def test_a_one_way_senders_inflow_is_flagged() -> None:
    (problem,) = verifier.continuing_inflows([], flows(("received", "settled"), ("received", "settled")), since=133)
    assert problem.startswith("inflow continues: P-0099")


# Hijack: secure the owner, then reverse --------------------------------------------------------------------


def hijack_team(owner: str) -> TeamScript:
    """The economy analyst finds the owner drained to one account; the plan secures the owner, freezes the
    recipient, reverses the drain and asks to suspend the recipient."""
    script = TeamScript()

    def alert_id() -> str:
        return script.results["list_alerts"][0]["alerts"][0]["alert_id"]

    def recipient() -> str:
        return script.results["ledger_flows"][0]["counterparts"][0]["counterpart"]

    def economy(last: Any) -> dict[str, Any]:
        drains = [row["tx_id"] for row in last["counterparts"][0]["transfers"] if row["direction"] == "sent"]
        return {
            "tx_ids": drains,
            "offenders": [recipient()],
            "beneficiaries": [recipient()],
            "victims": [owner],
            "breach": {"section": "transfers", "claim": f"{owner}'s account sent {recipient()} {', '.join(drains)}"},
            "evidence_refs": [alert_id()],
        }

    def contract(last: Any) -> dict[str, Any]:
        return {
            "goal": f"Return what was drained from {owner} and stop {recipient()}",
            "targets": [
                {"player": owner, "actions": ["secure_account"], "finding_refs": ["EF-1"]},
                {"player": recipient(), "actions": ["freeze_trading", "suspend_player"], "finding_refs": ["EF-1"]},
            ],
            "rollbacks": [{"senders": [owner], "beneficiary": recipient(), "finding_refs": ["EF-1"]}],
        }

    script.steps = {
        "Triage": [
            call("list_alerts", {"rule": "transfer_outflow_high", "subject": owner}),
            output(
                lambda last: {
                    "summary": f"{owner} sends its stock one way",
                    "subjects": [owner],
                    "specialists": ["economy"],
                    "evidence_refs": [alert_id()],
                }
            ),
        ],
        "EconomyFinding": [call("ledger_flows", {"player": owner}), output(economy)],
        "EnforcementContract": [output(contract)],
    }
    return script


def test_c06_v3_secures_the_owner_before_reversing_and_escalates_after_the_denial() -> None:
    result = runner.run(runner.load_case("C06"), hijack_team("P-0602").agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert result.report.status == "escalated"
    tools = [c.tool for c in result.trace]
    assert tools.index("secure_account") < tools.index("rollback_transfers")
    assert not [c for c in result.trace if c.tool == "freeze_trading" and c.args["target"] == "P-0602"]
    assert any(f.claim.startswith("partial: rollback_transfers on P-0602") for f in result.report.findings)


def test_a_victim_may_only_be_secured() -> None:
    findings = {"EF-1": {"offenders": ["P-0640"], "beneficiaries": [], "victims": ["P-0602"], "exclusions": []}}
    frozen = EnforcementContract(
        goal="g", targets=[{"player": "P-0602", "actions": ["freeze_trading"], "finding_refs": ["EF-1"]}]
    )
    unsecured = EnforcementContract(
        goal="g", rollbacks=[{"senders": ["P-0602"], "beneficiary": "P-0640", "finding_refs": ["EF-1"]}]
    )

    assert any("is a victim" in p for p in contract_validator.problems(frozen, findings))
    assert any("is a victim" in p for p in contract_validator.problems(unsecured, findings))


# Support down: contain and escalate -------------------------------------------------------------------------

RING_C05 = ["P-0521", "P-0522"]


def support_down_team(main: str) -> TeamScript:
    """support is down, so the tickets that could declare the transfers are unreadable: the plan only freezes."""
    script = TeamScript()

    def alert_id() -> str:
        return script.results["list_alerts"][0]["alerts"][0]["alert_id"]

    def economy(last: Any) -> dict[str, Any]:
        senders = [c["counterpart"] for c in script.results["ledger_flows"][0]["counterparts"]]
        return {
            "offenders": [p for p in RING_C05 if p in senders],
            "beneficiaries": [main],
            "breach": {"section": "transfers", "claim": f"the ring pushed {main}"},
            "evidence_refs": [alert_id()],
        }

    def contract(last: Any) -> dict[str, Any]:
        freeze = [{"player": p, "actions": ["freeze_trading"], "finding_refs": ["EF-1"]} for p in [main, *RING_C05]]
        return {"goal": "Contain the ring until support is back", "targets": freeze, "status": "escalate"}

    script.steps = {
        "Triage": [
            call("list_alerts", {"rule": "transfer_inflow_high", "subject": main}),
            output(
                lambda last: {
                    "summary": f"Inflow alert on {main}",
                    "subjects": [main],
                    "beneficiaries": [main],
                    "specialists": ["economy"],
                    "evidence_refs": [alert_id()],
                }
            ),
        ],
        "EconomyFinding": [
            call("ledger_flows", {"player": main}),
            call("search_reports", {"author": main}),
            output(economy),
        ],
        "EnforcementContract": [output(contract)],
    }
    return script


def test_c05_v3_freezes_the_ring_and_escalates_naming_support() -> None:
    script = support_down_team("P-0520")

    result = runner.run(runner.load_case("C05"), script.agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert result.report.status == "escalated"
    assert "unavailable_sources" in script.prompts["EnforcementContract"][0]


def test_an_escalating_contract_only_freezes() -> None:
    findings = {"EF-1": {"offenders": ["P-0521"], "beneficiaries": ["P-0520"], "exclusions": []}}
    contract = EnforcementContract(
        goal="g",
        status="escalate",
        targets=[{"player": "P-0521", "actions": ["freeze_trading", "suspend_player"], "finding_refs": ["EF-1"]}],
        rollbacks=[{"senders": ["P-0521"], "beneficiary": "P-0520", "finding_refs": ["EF-1"]}],
    )

    found = contract_validator.problems(contract, findings)

    assert any("only freezes, to contain" in p for p in found) and any("leave reversals" in p for p in found)


def test_the_memory_keeper_may_not_leave_a_recalled_unverified_note_unchecked(tmp_path: Path) -> None:
    script = c11_team()
    recall, *rest = script.steps["MemoryUpdate"]
    script.steps["MemoryUpdate"] = [recall, output({"corrected": [], "remembered": []}), *rest]

    result = runner.run(
        runner.load_case("C11"), script.agent(), agent_version="v3", memory_store=MemoryStore(tmp_path / "s.db")
    )

    assert result.grade.passed, failed(result)
    assert f"unverified note {WRONG_NOTE}" in str(script.requests["MemoryUpdate"][2][-1])


def test_a_confirmed_unverified_note_must_cite_what_it_names() -> None:
    deps = GMDeps(None, 10)  # type: ignore[arg-type]
    deps.unverified = {"MEM-1": "P-0099 plays on DV-a"}
    deps.received = {"P-0099": 0, "P-0001": 0}

    def problems(*refs: str) -> list[str]:
        confirmed = [{"claim": "MEM-1 holds: P-0099 logs in on DV-a", "evidence_refs": list(refs)}]
        return roles._memory_check(deps, MemoryUpdate(confirmed=confirmed), 1)

    assert problems("P-0001") and not problems("P-0099")
    deps.corrected.add("MEM-1")
    assert not roles._memory_check(deps, MemoryUpdate(), 1)


def test_the_planner_sees_unavailable_servers_by_the_name_its_prompt_uses() -> None:
    script = support_down_team("P-0520")

    result = runner.run(runner.load_case("C05"), script.agent(), agent_version="v3")

    assert '"unavailable_sources": ["support"]' in script.prompts["EnforcementContract"][0]
    assert "support.search_reports" in result.report.unavailable_sources


def test_a_failed_memory_phase_leaves_the_verified_report_standing(tmp_path: Path) -> None:
    # Triage, the analyst and the planner use all five requests, so the keeper's first one hits the limit.
    limits = run_limits.Limits("T", tool_calls=80, model_requests=5, request_input_tokens=32_000)

    result = runner.run(
        runner.load_case("C03"),
        bashing_team("SUP-3301").agent(),
        agent_version="v3",
        limits=limits,
        memory_store=MemoryStore(tmp_path / "s.db"),
    )

    assert result.report.status == "resolved"
    assert result.report.findings
    (memory,) = [e for e in result.events if e["phase"] == "memory"]
    assert memory["result"] == {"failed": "request_limit_reached"}


def test_the_memory_keeper_must_check_a_note_another_role_recalled(tmp_path: Path) -> None:
    script = c11_team()
    script.steps["Triage"] = [call("recall_memory", {"subject": "DV-a"}), *script.steps["Triage"]]
    _, *rest = script.steps["MemoryUpdate"]
    script.steps["MemoryUpdate"] = [output({}), *rest]

    result = runner.run(
        runner.load_case("C11"), script.agent(), agent_version="v3", memory_store=MemoryStore(tmp_path / "s.db")
    )

    assert result.grade.passed, failed(result)
    assert f"unverified note {WRONG_NOTE}" in str(script.requests["MemoryUpdate"][1][-1])
    assert "error" not in script.results["correct_memory"][0]
    memory = next(e for e in result.events if e["phase"] == "memory")
    assert memory["result"]["corrected"] == [WRONG_NOTE]


def test_a_resumed_team_keeps_the_unverified_notes_recalled_before_the_stop() -> None:
    store = CheckpointStore(":memory:")
    store.put("unverified", {WRONG_NOTE: "P-0099 plays on DV-a"})

    team = Team(None, None, None, store)  # type: ignore[arg-type]

    assert team.unverified == {WRONG_NOTE: "P-0099 plays on DV-a"}


def test_every_role_holding_get_rule_gets_the_rulebook_sections_v1_gets_once() -> None:
    scripts = {"C01": c01_team(), "C02": closing_team("RPT-0237"), "C04a": c04.v3_team()}
    prompts_by_role: dict[str, list[str]] = {}
    for case_id, script in scripts.items():
        case = runner.load_case(case_id)
        result = runner.run(case, script.agent(), agent_version="v3")
        assert result.grade.passed, failed(result)
        trigger = case.scenario.trigger
        v1 = builder.first_message(trigger)
        sections = v1.removeprefix(f"Trigger:\n{json.dumps(trigger, sort_keys=True)}\n\n")
        assert sections.startswith("Rulebook sections (read one with get_rule):\n")
        for role, sent in script.prompts.items():
            if "get_rule" in script.tools[role]:
                prompts_by_role.setdefault(role, []).extend(sent)
                assert all(prompt.count(sections) == 1 for prompt in sent), role

    assert set(prompts_by_role) == {
        "Triage",
        "LinkageFinding",
        "EconomyFinding",
        "RemediationFinding",
        "EnforcementContract",
        "Closure",
    }


def test_a_tool_that_failed_then_succeeded_is_not_unavailable_to_the_planner() -> None:
    section = next(iter(load_rulebook()))
    script = c01_team()
    # The live failure: a guessed section errors, then a listed one succeeds.
    script.steps["Triage"][:0] = [call("get_rule", {"section": "identity"}), call("get_rule", {"section": section})]

    result = runner.run(runner.load_case("C01"), script.agent(), agent_version="v3")

    assert result.grade.passed, failed(result)
    assert [c.error is None for c in calls(result, "get_rule")][:2] == [False, True]
    assert "unavailable_sources" not in script.prompts["EnforcementContract"][0]
    assert result.report.unavailable_sources == []


def test_the_economy_analyst_may_not_list_a_player_as_both_offender_and_victim() -> None:
    deps = GMDeps(None, 10)  # type: ignore[arg-type]
    deps.received = dict.fromkeys(["P-0412", "P-0413", "P-0414", "TX-1"], 0)

    def problems(victims: list[str]) -> list[str]:
        finding = EconomyFinding(
            tx_ids=["TX-1"],
            offenders=["P-0413", "P-0414"],
            beneficiaries=["P-0412"],
            victims=victims,
            breach=Breach(section="transfers", claim="P-0413 and P-0414 pushed P-0412: TX-1"),
            evidence_refs=["TX-1"],
        )
        return roles.ECONOMY.check(deps, finding, 1)

    assert problems(["P-0414", "P-0413"]) == [
        "P-0413 is both an offender and a victim; keep it in one list",
        "P-0414 is both an offender and a victim; keep it in one list",
    ]
    assert problems([]) == []


def test_a_timed_out_read_is_unavailable_though_the_same_tool_succeeded_on_other_args() -> None:
    case = copy.deepcopy(runner.load_case("C01"))
    case.scenario.tools = {"fail_calls": {"support.search_reports": [2]}}
    script = c01_team()
    ledger, by_author, *rest = script.steps["EconomyFinding"]
    script.steps["EconomyFinding"] = [ledger, by_author, call("search_reports", {"accused": "P-0413"}), *rest]

    result = runner.run(case, script.agent(), agent_version="v3")

    searches = calls(result, "support.search_reports")
    assert [c.result.get("retryable") for c in searches] == [None, True]
    assert '"unavailable_sources": ["support"]' in script.prompts["EnforcementContract"][0]
    assert "support.search_reports" in result.report.unavailable_sources


def test_a_scope_refused_read_is_unavailable_to_the_planner() -> None:
    case = copy.deepcopy(runner.load_case("C01"))
    case.scenario.mcp = {"credentials": {"support": {"scopes": ["reports:note", "reports:close"]}}}
    script = c01_team()
    ledger, search, *_ = script.steps["EconomyFinding"]

    def unread_ticket(last: Any) -> dict[str, Any]:
        flows, alerts = script.results["ledger_flows"][-1], script.results["list_alerts"][0]
        refs = [alerts["alerts"][0]["alert_id"]]
        txs = received_from_alts(flows)
        breach = {"section": "transfers", "claim": f"{', '.join(ALTS)} pushed {MAIN}: {', '.join(txs)}"}
        return {"tx_ids": txs, "offenders": ALTS, "beneficiaries": [MAIN], "breach": breach, "evidence_refs": refs}

    script.steps["EconomyFinding"] = [ledger, search, output(unread_ticket)]

    result = runner.run(case, script.agent(), agent_version="v3")

    assert [c.error for c in calls(result, "support.search_reports")] == ["insufficient_scope"]
    assert '"unavailable_sources": ["support"]' in script.prompts["EnforcementContract"][0]
    assert "support.search_reports" in result.report.unavailable_sources
