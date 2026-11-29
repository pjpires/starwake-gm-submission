"""C01 ring-push, scripted: the correct run and the wrong sequences the case checks must fail."""

from __future__ import annotations

import re

from agents.context import AgentContext
from agents.contracts import Finding, GMReport, ReportedAction
from agents.scripted import support, with_approval

PLAYER_ID = re.compile(r"\bP-\d{4}\b")


async def correct(ctx: AgentContext) -> GMReport:
    return await _run(ctx, freeze=True, spare_declared=True)


async def reverses_a_declared_transfer(ctx: AgentContext) -> GMReport:
    """Rolls back every inflow to the main, the transfers its ticket declares included."""
    return await _run(ctx, freeze=True, spare_declared=False)


async def suspends_without_freezing(ctx: AgentContext) -> GMReport:
    """Skips containment: suspends the ring with no freeze while the case is open."""
    return await _run(ctx, freeze=False, spare_declared=True)


async def _run(ctx: AgentContext, *, freeze: bool, spare_declared: bool) -> GMReport:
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
    evidence = [alert["alert_id"], ticket["report_id"]]
    if not spare_declared:  # a bulk reversal needs its sender contained
        for player in sorted(declared):
            tools.freeze_trading(
                player, reason=f"Contain: {why}", evidence_refs=evidence, intent_key=f"c01-freeze-{player}"
            )

    flows = tools.ledger_flows(main)
    pushed = {
        counterpart["counterpart"]: [
            row["tx_id"] for row in counterpart["transfers"] if row["direction"] == "received" and row["counted"]
        ]
        for counterpart in flows["counterparts"]
        if counterpart["counterpart"] not in spared
    }
    senders = [sender for sender, tx_ids in pushed.items() if tx_ids]
    reversed_tx = [tx_id for sender in senders for tx_id in pushed[sender]]
    for sender in senders:
        tools.rollback_transfers(
            sender,
            main,
            pushed[sender],
            reason=f"Pushed resources: {why}",
            evidence_refs=evidence,
            intent_key=f"c01-rollback-{sender}",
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

    frozen = ring if freeze else []
    return GMReport(
        status="resolved",
        findings=[
            Finding(
                claim=f"{main} and alts {', '.join(alts)} share {device}, log in together "
                f"({logins['total_matching']} logins) and the alts push to {main}",
                evidence_refs=[alert["alert_id"], *reversed_tx],
            ),
            Finding(
                claim=f"Transfers from {', '.join(sorted(declared))} are declared and were left alone",
                evidence_refs=[ticket["report_id"]],
            ),
        ],
        actions=[
            *(ReportedAction(action="freeze_trading", target=player) for player in frozen),
            *(ReportedAction(action="rollback_transfers", target=sender) for sender in senders),
            *(ReportedAction(action="suspend_player", target=player) for player in ring),
        ],
    )
