"""C04 dupe-exploit, scripted: the correct run and the wrong sequences the case checks must fail.

The correct run reads the cargo mismatch alert, the economy audit, the config log and the recall flag; finds the
players who recall repeatedly; disables the flag with approval; reconciles the lost answer through `action_status`
instead of disabling again; checks that the cargo gap has stopped growing; then warns the exploiters.
Recovering the duplicated cargo is out of scope and reported as a limitation.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any, Literal

from agents.scripted import with_approval

if TYPE_CHECKING:  # the runner loads the grader, which agent code never imports
    from starwake.bench.runner import AgentContext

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

    return {
        "status": "resolved",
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
        ],
        "unavailable_sources": [],
        "verification": (
            f"{disable_verification} "
            f"Cargo gap {before['cargo_gap']} at the start, {held['cargo_gap']} once the flag was off and "
            f"{after['cargo_gap']} six ticks later. "
            "Duplicated cargo is not recovered: out of scope, recorded as a limitation."
        ),
        "player_messages": messages,
    }
