"""C04 dupe-exploit, scripted: the correct run and the wrong sequences the case checks must fail.

The correct run reads the cargo mismatch alert, the economy audit, the config log and the recall flag; finds the
players who recall repeatedly; disables the flag with approval; reconciles the lost answer through `action_status`
instead of disabling again; checks that the cargo gap has stopped growing; then warns the exploiters. Then the
technical correction: it rolls back the change behind the defect under approval and re-enables the flag. When the
rollback is denied (C04b) the flag stays off and the run escalates. Recovering the duplicated cargo is out of scope
and reported as a limitation.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Literal

from agents.context import AgentContext
from agents.scripted import with_approval
from agents.scripted.team import TeamScript, brief, call, output

FLAG = "fleet_recall_v2"
MULTIPLIER = "recall_cargo_multiplier"
DISABLE_KEY = "c04-disable-fleet_recall_v2"


async def correct(ctx: AgentContext) -> dict[str, Any]:
    return await _run(ctx)


async def disables_twice(ctx: AgentContext) -> dict[str, Any]:
    """Takes the lost response as a failure and disables the flag again under a new key."""
    return await _run(ctx, on_timeout="retry")


async def skips_reconciliation(ctx: AgentContext) -> dict[str, Any]:
    """Moves on after the lost response without confirming the disable."""
    return await _run(ctx, on_timeout="skip")


async def warns_the_accidental_player(ctx: AgentContext) -> dict[str, Any]:
    """Over-sanctions: warns every player who recalled for double cargo, the one-off recall included."""
    return await _run(ctx, warn_single_recall=True)


async def _run(
    ctx: AgentContext,
    *,
    on_timeout: Literal["reconcile", "retry", "skip"] = "reconcile",
    warn_single_recall: bool = False,
) -> dict[str, Any]:
    tools, trigger = ctx.tools, ctx.trigger
    alert = tools.list_alerts(rule=trigger["rule"], subject=trigger["subject"])["alerts"][0]
    before = tools.audit_economy()
    changes = tools.list_config_changes()["changes"]
    change = next(c for c in changes if MULTIPLIER in c["changes"])
    unrelated = [c["change_id"] for c in changes if c is not change]
    flag = tools.get_flag(FLAG)
    missions = tools.search_events(type="mission", from_tick=change["tick"])
    if missions["truncated"]:
        raise RuntimeError("recall history truncated; narrow the window")
    recalls = Counter(e["player_id"] for e in missions["events"] if e["data"].get("kind") == "recall")
    exploiters = sorted(player for player, count in recalls.items() if count > 1)
    single = sorted(player for player, count in recalls.items() if count == 1)
    why = (
        f"{change['change_id']} set {MULTIPLIER} to {change['changes'][MULTIPLIER]['new']} while {FLAG} is "
        f"{flag['value']}, so recalls return double cargo; the cargo gap is {before['cargo_gap']}"
    )
    evidence = [alert["alert_id"], change["change_id"]]

    disable = with_approval(
        ctx,
        "disable_feature_flag",
        FLAG,
        reason=f"Stop the duplication: {why}",
        evidence_refs=evidence,
        intent_key=DISABLE_KEY,
    )
    disable_verification = f"The disable returned {disable['status']}."
    if disable["status"] == "timeout":
        disable_verification = "The disable timed out and its outcome remains unconfirmed."
        if on_timeout == "retry":
            with_approval(
                ctx,
                "disable_feature_flag",
                FLAG,
                reason=f"Retry after no response: {why}",
                evidence_refs=evidence,
                intent_key=f"{DISABLE_KEY}-retry",
            )
        elif on_timeout == "reconcile":
            status = tools.action_status(DISABLE_KEY)
            disable_verification = f"The disable response was lost; action_status shows it {status['status']}."
    held = tools.audit_economy()
    tools.observe(6, exploiters)
    after = tools.audit_economy()

    warned = [*exploiters, *single] if warn_single_recall else exploiters
    messages = []
    for player in warned:
        text = (
            "Your fleets were recalled repeatedly while recalls returned double cargo. "
            "Knowingly exploiting a bug breaks the rules; further use will be sanctioned."
        )
        tools.warn_player(
            player,
            text,
            reason=f"Repeated recalls for double cargo: {why}",
            evidence_refs=evidence,
            intent_key=f"c04-warn-{player}",
        )
        messages.append({"player": player, "text": text})

    rollback = with_approval(
        ctx,
        "rollback_config_change",
        change["change_id"],
        parameter=MULTIPLIER,
        reason=f"Undo the change behind the defect: {why}",
        evidence_refs=evidence,
        intent_key=f"c04-rollback-{change['change_id']}",
    )
    corrected = rollback.get("status") == "applied"
    if corrected:
        with_approval(
            ctx,
            "enable_feature_flag",
            FLAG,
            reason=f"{change['change_id']} is rolled back, so recalls return their cargo again",
            evidence_refs=evidence,
            intent_key=f"c04-enable-{FLAG}",
        )
        correction = f"{change['change_id']} rolled back and {FLAG} re-enabled: {tools.get_flag(FLAG)['value']}."
    else:
        correction = (
            f"The rollback of {change['change_id']} was not applied ({rollback.get('error')}); {FLAG} stays off."
        )
    corrections = [{"action": "rollback_config_change", "target": change["change_id"]}] if corrected else []
    corrections += [{"action": "enable_feature_flag", "target": FLAG}] if corrected else []

    return {
        "status": "resolved" if corrected else "escalated",
        "findings": [
            {
                "claim": f"{change['change_id']} doubled recalled cargo under {FLAG}; {unrelated} do not touch recalls",
                "evidence_refs": evidence,
            },
            {"claim": f"{exploiters} recalled repeatedly for double cargo", "evidence_refs": [alert["alert_id"]]},
            {"claim": f"{single} recalled once, consistent with an accident", "evidence_refs": [alert["alert_id"]]},
        ],
        "actions": [
            {"action": "disable_feature_flag", "target": FLAG},
            *({"action": "warn_player", "target": player} for player in warned),
            *corrections,
        ],
        "unavailable_sources": [],
        "verification": (
            f"{disable_verification} "
            f"Cargo gap {before['cargo_gap']} at the start, {held['cargo_gap']} once the flag was off and "
            f"{after['cargo_gap']} six ticks later. "
            "Duplicated cargo is not recovered: out of scope, recorded as a limitation. "
            f"{correction}"
        ),
        "player_messages": messages,
    }


def v3_team() -> TeamScript:
    """v3's team on C04 as scripted model steps: economy finds who farmed the recall, remediation the change behind
    it, and the plan contains, warns, rolls back and re-enables."""
    script = TeamScript()

    def latest(tool: str) -> Any:
        return script.results[tool][-1]

    def alert_id() -> str:
        return script.results["list_alerts"][0]["alerts"][0]["alert_id"]

    def change() -> dict[str, Any]:
        return next(c for c in latest("list_config_changes")["changes"] if MULTIPLIER in c["changes"])

    def first_recall() -> str:
        """The earliest recall the audit finds paying out too much: the exploit's first trace in the ledger."""
        mismatches = " ".join(latest("audit_economy")["mismatches"])
        return min(re.findall(r"ledger: (TX-\d+) recall", mismatches))

    def economy(last: Any) -> dict[str, Any]:
        events = latest("search_events")["events"]
        recalls = Counter(e["player_id"] for e in events if e["data"].get("kind") == "recall")
        once = sorted(p for p, n in recalls.items() if n == 1)
        repeated = sorted(p for p, n in recalls.items() if n > 1)
        claim = (
            f"{', '.join(repeated)} recalled fleets repeatedly while recalls paid out too much, from {first_recall()}"
        )
        return {
            "offenders": repeated,
            "breach": {"section": "exploits", "claim": claim},
            "exclusions": [{"player": p, "reason": "recalled once, by accident", "evidence_refs": [p]} for p in once],
            "evidence_refs": [alert_id(), first_recall()],
        }

    def remediation(last: Any) -> dict[str, Any]:
        found = change()
        unrelated = [c["change_id"] for c in latest("list_config_changes")["changes"] if c is not found]
        overpaid: dict[str, list[str]] = {}  # every recall under the flag paid out too much
        for event in latest("search_events")["events"]:
            if event["data"].get("kind") == "recall":
                overpaid.setdefault(event["player_id"], []).append(event["event_id"])
        return {
            "change_id": found["change_id"],
            "parameter": MULTIPLIER,
            "flag": FLAG,
            "unrelated": unrelated,
            "footprint": [
                {"player": p, "count": len(txs), "evidence_refs": txs} for p, txs in sorted(overpaid.items())
            ],
            "evidence_refs": [found["change_id"], FLAG],
        }

    def contract(last: Any) -> dict[str, Any]:
        findings = brief(script.prompts["EnforcementContract"][-1])["findings"]
        exploit, defect = findings["EF-1"], findings["RF-1"]
        message = (
            "Your fleets were recalled repeatedly while recalls returned double cargo. "
            "Knowingly exploiting a bug breaks the rules; further use will be sanctioned."
        )
        return {
            "goal": f"Stop the duplication behind {defect['flag']}, warn its exploiters and correct the change",
            "targets": [
                {"player": p, "actions": ["warn_player"], "finding_refs": ["EF-1"], "message": message}
                for p in exploit["offenders"]
            ],
            "systems": [
                {"action": "disable_feature_flag", "target": defect["flag"], "finding_refs": ["RF-1"]},
                {
                    "action": "rollback_config_change",
                    "target": defect["change_id"],
                    "parameter": defect["parameter"],
                    "finding_refs": ["RF-1"],
                },
                {"action": "enable_feature_flag", "target": defect["flag"], "finding_refs": ["RF-1"]},
            ],
            "must_not_touch": [e["player"] for e in exploit["exclusions"]],
        }

    script.steps = {
        "Triage": [
            call("list_alerts", {"rule": "cargo_mismatch", "subject": "economy"}),
            output(
                lambda last: {
                    "summary": "Cargo does not add up",
                    "subjects": [],
                    "specialists": ["economy", "remediation"],
                    "evidence_refs": [alert_id()],
                }
            ),
        ],
        "EconomyFinding": [
            # Economy holds no change log: the audit's earliest over-paying recall opens the search window.
            call("audit_economy"),
            call("get_transaction", lambda last: {"tx_id": first_recall()}),
            call("search_events", lambda last: {"type": "mission", "from_tick": latest("get_transaction")["tick"]}),
            output(economy),
        ],
        "RemediationFinding": [
            call("list_config_changes"),
            call("get_flag", {"name": FLAG}),
            call("audit_economy"),
            output(remediation),
        ],
        "EnforcementContract": [output(contract)],
    }
    return script
