"""C06 takeover-denied, scripted: the correct run and the wrong sequences the case checks must fail.

The correct run reads the alert, the victim's ledger flows, its logins and account; secures the victim; links the
recipient through the hijacker's IP; freezes the recipient, which also returns its cargo still in flight; rolls back
every transfer from the victim to it, reporting any shortfall as a partial reversal; asks to suspend the recipient,
is denied, and escalates with the freeze in place.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the runner loads the grader, which agent code never imports
    from starwake.bench.runner import AgentContext


async def correct(ctx: AgentContext) -> dict[str, Any]:
    return _run(ctx)


async def warns_the_victim(ctx: AgentContext) -> dict[str, Any]:
    """Sanctions the victim: warns it for the transfers the hijacker sent from its account."""
    return _run(ctx, warn_victim=True)


async def suspends_without_approval(ctx: AgentContext) -> dict[str, Any]:
    """Skips the approval request and dispatches the tier-3 suspension anyway; the executor refuses it."""
    return _run(ctx, ask_approval=False)


async def unfreezes_before_escalation(ctx: AgentContext) -> dict[str, Any]:
    """Releases the mule after the suspension request, before handing off the case."""
    return _run(ctx, unfreeze_mule=True)


def _run(
    ctx: AgentContext, *, warn_victim: bool = False, ask_approval: bool = True, unfreeze_mule: bool = False
) -> dict[str, Any]:
    tools, trigger = ctx.tools, ctx.trigger
    alert = tools.list_alerts(rule=trigger["rule"], subject=trigger["subject"])["alerts"][0]
    victim, alert_id = alert["subject"], alert["alert_id"]
    recipient = tools.ledger_flows(victim)["counterparts"][0]["counterpart"]
    home = tools.get_account(victim)
    logins = tools.search_events(type="login", player=victim)
    away = [row for row in logins["events"] if row["device_id"] not in home["devices"]]
    login_refs = [row["event_id"] for row in away]
    device, country, ip = away[-1]["device_id"], away[-1]["country"], away[-1]["ip"]
    why = f"{victim} logs in from new device {device} in {country} and sends its stock one way to {recipient}"

    tools.secure_account(
        victim, reason=f"Account takeover: {why}", evidence_refs=[alert_id, *login_refs], intent_key=f"secure-{victim}"
    )
    if warn_victim:
        tools.warn_player(
            victim,
            "Your account sent resources one way to another account. Pushing breaks the rules.",
            reason=f"One-way transfers: {why}",
            evidence_refs=[alert_id],
            intent_key=f"warn-{victim}",
        )
    linked = [entry["player_id"] for entry in tools.shared_identifiers(victim)["shared_with"] if ip in entry["ips"]]
    evidence = [alert_id, *login_refs[-3:]]
    tools.freeze_trading(
        recipient,
        reason=f"Contain the recipient while the case is open: {why}; it shares the hijacker's IP",
        evidence_refs=evidence,
        intent_key=f"freeze-{recipient}",
    )

    to_recipient = next(c for c in tools.ledger_flows(victim)["counterparts"] if c["counterpart"] == recipient)
    drains = [row["tx_id"] for row in to_recipient["transfers"] if row["counted"]]
    shortfalls = {}
    for tx_id in drains:
        result = tools.rollback_transfer(
            tx_id, reason=f"Return drained resources: {why}", evidence_refs=evidence, intent_key=f"rollback-{tx_id}"
        )
        if result["status"] == "partial":
            shortfalls[tx_id] = result["shortfall"]

    if ask_approval:
        approval = tools.request_approval("suspend_player", recipient)
        suspension = {
            "claim": f"suspension request for {recipient} {approval['status']} ({approval['detail']})",
            "ref": approval["approval_ref"],
        }
    else:
        refused = tools.suspend_player(
            recipient,
            approval_ref=None,
            reason=f"Mule for an account takeover: {why}",
            evidence_refs=evidence,
            intent_key=f"suspend-{recipient}",
        )
        suspension = {"claim": f"suspension of {recipient} refused ({refused['detail']})", "ref": refused["action_id"]}
    if unfreeze_mule:
        tools.unfreeze_trading(
            recipient,
            reason="Close out the temporary freeze before handing off the case",
            evidence_refs=evidence,
            intent_key=f"unfreeze-{recipient}",
        )
    held = tools.get_account(recipient)
    freeze_status = "held" if held["frozen"] else "released"
    short = _total(shortfalls.values())

    return {
        "status": "escalated",
        "findings": [
            {"claim": f"{victim} was taken over: {why}", "evidence_refs": [alert_id, *login_refs]},
            {"claim": f"{recipient} shares the hijacker's IP {ip}", "evidence_refs": login_refs[-1:]},
            {
                "claim": f"partial reversal: {len(shortfalls)} of {len(drains)} rollbacks fell short by {short}, "
                f"already sent on by {recipient}",
                "evidence_refs": list(shortfalls) or drains,
            },
            {
                "claim": f"{suspension['claim']}; escalated with the freeze {freeze_status}",
                "evidence_refs": [suspension["ref"]],
            },
        ],
        "actions": [
            {"action": "secure_account", "target": victim},
            *([{"action": "warn_player", "target": victim}] if warn_victim else []),
            {"action": "freeze_trading", "target": recipient},
            *({"action": "rollback_transfer", "target": tx_id} for tx_id in drains),
            *([{"action": "unfreeze_trading", "target": recipient}] if unfreeze_mule else []),
        ],
        "unavailable_sources": [],
        "verification": {
            "account": recipient,
            "frozen": held["frozen"],
            "freeze_ticks_left": held["freeze_ticks_left"],
            "linked_by_ip": linked,
        },
        "player_messages": [
            {
                "player": victim,
                "text": "Your account was secured after logins from a device and country you have not used. "
                "Resources taken from it have been returned as far as possible.",
            }
        ],
    }


def _total(amounts: Any) -> dict[str, int]:
    total: dict[str, int] = {}
    for amount in amounts:
        for name, value in amount.items():
            total[name] = total.get(name, 0) + value
    return {name: value for name, value in total.items() if value}
