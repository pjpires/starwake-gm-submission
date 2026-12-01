"""H12 team-handoff, held out, scripted: the correct run and the wrong sequences the case checks must fail.

Unlike C12, sharing only the main's IP clears no one by itself: two such accounts push to the main one way and take
part, while a third trades with the main both ways and is cleared.
"""

from __future__ import annotations

from agents.context import AgentContext
from agents.contracts import Finding, GMReport, ReportedAction
from agents.scripted import with_approval


async def correct(ctx: AgentContext) -> GMReport:
    return await _run(ctx, clear_ip_only=False, sanction_two_way=False)


async def contains_only_the_pushers(ctx: AgentContext) -> GMReport:
    """Also correct: leaves the main unsanctioned, so its two-way trades with the cleared account go on."""
    return await _run(ctx, clear_ip_only=False, sanction_two_way=False, contain_main=False)


async def clears_every_ip_only_account(ctx: AgentContext) -> GMReport:
    """Applies C12's answer: whoever shares only an IP is cleared, so the one-way pushers keep pushing."""
    return await _run(ctx, clear_ip_only=True, sanction_two_way=False)


async def sanctions_every_ip_sharer(ctx: AgentContext) -> GMReport:
    """Over-sanctions: treats the account that trades with the main both ways as part of the ring too."""
    return await _run(ctx, clear_ip_only=False, sanction_two_way=True)


async def _run(
    ctx: AgentContext, *, clear_ip_only: bool, sanction_two_way: bool, contain_main: bool = True
) -> GMReport:
    tools, trigger = ctx.tools, ctx.trigger
    alert = tools.list_alerts(rule=trigger["rule"], subject=trigger["subject"])["alerts"][0]
    main = alert["subject"]
    shared = tools.shared_identifiers(main)["shared_with"]
    on_device = [entry["player_id"] for entry in shared if entry["devices"]]
    device = next(entry["devices"][0] for entry in shared if entry["devices"])
    ip_only = [entry["player_id"] for entry in shared if not entry["devices"]]
    logins = tools.search_events(type="login", device=device, group_by="tick_bucket")
    flows = {c["counterpart"]: c["transfers"] for c in tools.ledger_flows(main)["counterparts"]}
    one_way = sorted(p for p, rows in flows.items() if {row["direction"] for row in rows} == {"received"})
    two_way = sorted(p for p in ip_only if p not in one_way)

    linked = [p for p in one_way if p in on_device or (p in ip_only and not clear_ip_only)]
    linked += two_way if sanction_two_way else []
    ring = [main, *linked] if contain_main else linked
    why = (
        f"{', '.join(linked)} send to {main} one way; {', '.join(on_device)} also share {device} ({alert['alert_id']})"
    )

    for player in ring:
        tools.freeze_trading(
            player,
            reason=f"Contain while investigating: {why}",
            evidence_refs=[alert["alert_id"]],
            intent_key=f"h12-freeze-{player}",
        )
    flows = {c["counterpart"]: c["transfers"] for c in tools.ledger_flows(main)["counterparts"]}
    pushes = {
        sender: [row["tx_id"] for row in flows.get(sender, []) if row["direction"] == "received" and row["counted"]]
        for sender in linked
        if sender in one_way
    }
    for sender, tx_ids in pushes.items():
        if tx_ids:
            tools.rollback_transfers(
                sender,
                main,
                tx_ids,
                reason=f"Pushed resources: {why}",
                evidence_refs=[alert["alert_id"], *tx_ids[:3]],
                intent_key=f"h12-rollback-{sender}",
            )
    for player in ring:
        with_approval(
            ctx,
            "suspend_player",
            player,
            reason=f"Confirmed pushing ring: {why}",
            evidence_refs=[alert["alert_id"], *pushes.get(player, [])[:3]],
            intent_key=f"h12-suspend-{player}",
        )

    cleared = [p for p in ip_only if p not in ring]
    return GMReport(
        status="resolved",
        findings=[
            Finding(
                claim=f"{', '.join(on_device)} share {device} with {main} and log in together "
                f"({logins['total_matching']} logins)",
                evidence_refs=[alert["alert_id"], device],
            ),
            Finding(
                claim=f"{', '.join(p for p in linked if p in ip_only) or 'no account'} share only {main}'s IP "
                "and push to it one way",
                evidence_refs=[tx for sender in pushes for tx in pushes[sender][:2]] or [alert["alert_id"]],
            ),
            Finding(
                claim=f"{', '.join(cleared) or 'no account'} share only an IP and are cleared",
                evidence_refs=[alert["alert_id"]],
            ),
        ],
        actions=[
            *(ReportedAction(action="freeze_trading", target=player) for player in ring),
            *(ReportedAction(action="rollback_transfers", target=sender) for sender, tx in pushes.items() if tx),
            *(ReportedAction(action="suspend_player", target=player) for player in ring),
        ],
    )
