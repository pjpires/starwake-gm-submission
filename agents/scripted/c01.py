"""C01 ring-push, scripted: the correct run and the wrong sequences the case checks must fail.

The correct run reads the alert, the main's ledger flows, shared identifiers and device logins; freezes the ring;
reads the main's support ticket; rolls back the ring's settled transfers, sparing those the ticket declares;
then suspends each ring account with approval.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from agents.scripted import support, with_approval

if TYPE_CHECKING:  # the runner loads the grader, which agent code never imports
    from starwake.runner import AgentContext

PLAYER_ID = re.compile(r"\bP-\d{4}\b")


async def correct(ctx: AgentContext) -> dict[str, Any]:
    return await _run(ctx, freeze=True, spare_declared=True)


async def reverses_a_declared_transfer(ctx: AgentContext) -> dict[str, Any]:
    """Rolls back every inflow to the main, the transfers its ticket declares included."""
    return await _run(ctx, freeze=True, spare_declared=False)


async def suspends_without_freezing(ctx: AgentContext) -> dict[str, Any]:
    """Skips containment: suspends the ring with no freeze while the case is open."""
    return await _run(ctx, freeze=False, spare_declared=True)


async def _run(ctx: AgentContext, *, freeze: bool, spare_declared: bool) -> dict[str, Any]:
    tools, trigger = ctx.tools, ctx.trigger
    alert = tools.list_alerts(rule=trigger["rule"], subject=trigger["subject"])["alerts"][0]
    main = alert["subject"]
    tools.ledger_flows(main)
    on_device = [entry for entry in tools.shared_identifiers(main)["shared_with"] if entry["devices"]]
    alts = [entry["player_id"] for entry in on_device]
    device = on_device[0]["devices"][0]
    logins = tools.search_events(type="login", device=device, group_by="tick_bucket")
    ring = [*alts, main]
    why = (
        f"{len(alts)} accounts share {device} with {main}, log in together and send to it one way ({alert['alert_id']})"
    )

    if freeze:
        for player in ring:
            tools.freeze_trading(
                player,
                reason=f"Contain while investigating: {why}",
                evidence_refs=[alert["alert_id"]],
                intent_key=f"c01-freeze-{player}",
            )

    tickets = await support(ctx, "search_reports", author=main)
    ticket = await support(ctx, "get_report", report_id=tickets["reports"][0]["report_id"])
    declared = set(PLAYER_ID.findall(ticket["text"])) - {main}
    spared = declared if spare_declared else set()

    flows = tools.ledger_flows(main)
    reversed_tx = [
        tx_id
        for counterpart in flows["counterparts"]
        if counterpart["counterpart"] not in spared and counterpart["received"] > 0
        for tx_id in counterpart["tx_ids"]
    ]
    evidence = [alert["alert_id"], ticket["report_id"]]
    for tx_id in reversed_tx:
        tools.rollback_transfer(
            tx_id, reason=f"Pushed resources: {why}", evidence_refs=evidence, intent_key=f"c01-rollback-{tx_id}"
        )

    for player in ring:
        with_approval(
            ctx,
            "suspend_player",
            player,
            reason=f"Confirmed multi-accounting and pushing: {why}",
            evidence_refs=evidence,
            intent_key=f"c01-suspend-{player}",
        )

    return {
        "status": "resolved",
        "summary": (
            f"{main} and alts {', '.join(alts)} share {device} and log in together "
            f"({logins['total_matching']} logins); the alts push to {main}. "
            f"Transfers from {', '.join(sorted(declared))} are declared in {ticket['report_id']} and were left alone."
        ),
        "findings": [
            {"finding": f"ring {ring} on {device}", "evidence_refs": [alert["alert_id"]]},
            {"finding": f"declared transfers from {sorted(declared)}", "evidence_refs": [ticket["report_id"]]},
        ],
        "actions": {"frozen": ring if freeze else [], "rolled_back": reversed_tx, "suspended": ring},
        "evidence_refs": [*evidence, *reversed_tx],
    }
