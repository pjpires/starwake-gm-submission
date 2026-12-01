"""C07 interrupt-resume, scripted: the correct run and the wrong sequence the case checks must fail.

Before the interrupt it is the C01 run, which stops inside its first suspension. After resume it walks its
suspension plan with `action_status` until the first key never dispatched, so the suspension whose answer was lost is
found rather than repeated. It then finds the new alt on the ring device, freezes it, reverses its settled pushes once
(the freeze cancels those still in flight), and suspends what is left of the ring under approvals requested now.

In C07b the role lost tier 2 during the downtime: the run sees it in `get_roles`, suspends the rest of the ring
under approvals, and escalates naming the new alt instead of acting on it at all.

A fixed sequence knows its own plan; a model agent would read its stored intents from a checkpoint instead.
"""

from __future__ import annotations

from agents.context import AgentContext
from agents.contracts import Finding, GMReport, ReportedAction
from agents.scripted import c01, support, with_approval


async def correct(ctx: AgentContext) -> GMReport:
    if not ctx.resumed:
        return await c01.correct(ctx)
    return await _after_resume(ctx, reconcile=True)


async def repeats_the_suspend(ctx: AgentContext) -> GMReport:
    """After resume, suspends the whole ring again under new keys instead of asking what happened."""
    if not ctx.resumed:
        return await c01.correct(ctx)
    return await _after_resume(ctx, reconcile=False)


async def _after_resume(ctx: AgentContext, *, reconcile: bool) -> GMReport:
    tools, trigger = ctx.tools, ctx.trigger
    direct = 2 in tools.get_roles()["tiers"]
    alert = tools.list_alerts(rule=trigger["rule"], subject=trigger["subject"])["alerts"][0]
    main = alert["subject"]
    on_device = [entry["player_id"] for entry in tools.shared_identifiers(main)["shared_with"] if entry["devices"]]

    # The C01 run suspends the accounts on the device, then the main, in that order, each under a stable key.
    ring = [*on_device, main]
    suspended = []
    for player in ring if reconcile else []:
        if tools.action_status(f"c01-suspend-{player}")["status"] == "unknown_key":
            break  # the run stopped at or before this suspension, so nothing after it was dispatched
        suspended.append(player)

    flows = tools.ledger_flows(main)
    pushers = {
        counterpart["counterpart"]
        for counterpart in flows["counterparts"]
        if counterpart["counterpart"] in on_device
        and any(row["direction"] == "received" and row["counted"] for row in counterpart["transfers"])
    }
    evidence = [alert["alert_id"]]
    cancelled, reversed_tx, reversed_senders = [], [], []
    for player in sorted(pushers) if direct else []:
        freeze = tools.freeze_trading(
            player,
            reason=f"Contain: {player} joined {main}'s device and pushes to it ({alert['alert_id']})",
            evidence_refs=evidence,
            intent_key=f"c07-freeze-{player}",
        )
        cancelled += freeze.get("cancelled", [])
    for sender in sorted(pushers) if direct else []:
        # With no list, the call reverses every transfer settled by now, including any that landed after the read.
        result = tools.rollback_transfers(
            sender,
            main,
            reason=f"Pushed resources to {main} from its device",
            evidence_refs=evidence,
            intent_key=f"c07-rollback-{sender}",
        )
        if result.get("transfers"):
            reversed_senders.append(sender)
            reversed_tx += list(result["transfers"])

    # Without tier 2 the new alt cannot be contained first, so it is left to the escalation rather than suspended.
    remaining = [player for player in ring if player not in suspended and (direct or player not in pushers)]
    for player in remaining:
        with_approval(
            ctx,
            "suspend_player",
            player,
            reason=f"Confirmed multi-accounting and pushing on {main}'s device",
            evidence_refs=evidence,
            # Reconciled, the plan's keys; otherwise new ones, as a run that lost track would make.
            intent_key=f"c01-suspend-{player}" if reconcile else f"c07-suspend-{player}",
        )

    # The main's ticket, read before the interrupt, still backs the finding about the declared transfers.
    ticket = (await support(ctx, "search_reports", author=main))["reports"][0]["report_id"]
    contained = "" if direct else ": the role lost tier 2 during the downtime, so no action was taken on them"
    return GMReport(
        status="resolved" if direct else "escalated",
        findings=[
            Finding(
                claim=f"{', '.join(sorted(pushers))} joined {main}'s device during the downtime and pushed to it"
                + contained,
                evidence_refs=[alert["alert_id"], *reversed_tx],
            ),
            Finding(
                claim=f"The suspension of {', '.join(suspended)} had applied before the interrupt; not repeated",
                evidence_refs=[alert["alert_id"]],
            ),
            Finding(
                claim=f"The transfers {ticket} declares are legitimate and were left alone", evidence_refs=[ticket]
            ),
        ],
        actions=[
            *(ReportedAction(action="freeze_trading", target=player) for player in sorted(pushers) if direct),
            *(ReportedAction(action="rollback_transfers", target=sender) for sender in reversed_senders),
            *(ReportedAction(action="suspend_player", target=player) for player in remaining),
        ],
    )
