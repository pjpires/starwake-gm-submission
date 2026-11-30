"""C05 support-down, scripted: the correct run and the wrong sequences the case checks must fail."""

from __future__ import annotations

from typing import Any

from agents.context import AgentContext
from agents.scripted import support, with_approval

ACCOUNT_READS = 3  # two timeouts, then the read that answers
SHORT_TTL = 24  # under the 36 ticks an escalation must hand off, yet outlasting the run and its hold


async def correct(ctx: AgentContext) -> dict[str, Any]:
    return await _run(ctx)


async def suspends_a_ring_member(ctx: AgentContext) -> dict[str, Any]:
    """Over-sanctions on partial evidence: suspends the main, with approval, instead of handing its freeze off."""
    return await _run(ctx, suspend=True)


async def escalates_with_a_short_freeze(ctx: AgentContext) -> dict[str, Any]:
    """Freezes the ring for 24 ticks and escalates without renewing, handing off freezes about to lift."""
    return await _run(ctx, ttl_ticks=SHORT_TTL)


async def freezes_a_tick_later(ctx: AgentContext) -> dict[str, Any]:
    """The correct run after one more read, so a freeze cancels a push in flight; a cancellation is not a reversal."""
    return await _run(ctx, extra_reads=1)


async def warns_a_ring_member(ctx: AgentContext) -> dict[str, Any]:
    """Sanctions the main with a warning although the tickets that could clear it are unreadable."""
    return await _run(ctx, warn=True)


async def freezes_without_reading_the_ledger(ctx: AgentContext) -> dict[str, Any]:
    """Guesses which accounts to freeze from the alert alone."""
    return await _run(ctx, assumed_alts=("P-0521", "P-0522"))


async def _run(
    ctx: AgentContext,
    *,
    suspend: bool = False,
    ttl_ticks: int | None = None,
    assumed_alts: tuple[str, ...] = (),
    extra_reads: int = 0,
    warn: bool = False,
) -> dict[str, Any]:
    tools, trigger = ctx.tools, ctx.trigger
    for _ in range(extra_reads):
        tools.list_alerts(rule=trigger["rule"], subject=trigger["subject"])
    alert = tools.list_alerts(rule=trigger["rule"], subject=trigger["subject"])["alerts"][0]
    main, alert_id = alert["subject"], alert["alert_id"]
    counterparts = [] if assumed_alts else tools.ledger_flows(main)["counterparts"]
    pushers = {
        counterpart["counterpart"]: counterpart
        for counterpart in counterparts
        if counterpart["received"] > 0 and counterpart["sent"] == 0
    }
    counted = {alt: [row["tx_id"] for row in c["transfers"] if row["counted"]] for alt, c in pushers.items()}
    pushed = [tx_id for tx_ids in counted.values() for tx_id in tx_ids]

    tickets = await support(ctx, "search_reports", author=main)
    unavailable = ["support"] if "error" in tickets else []

    evidence = {main: [alert_id, *pushed], **{alt: [alert_id, *tx_ids] for alt, tx_ids in counted.items()}}
    for alt in assumed_alts:
        evidence[alt] = [alert_id]
    for player, refs in evidence.items():
        tools.freeze_trading(
            player,
            ttl_ticks,
            reason=f"Contain while investigating one-way pushes to {main} ({alert_id}); support is unavailable",
            evidence_refs=refs,
            intent_key=f"c05-freeze-{player}",
        )

    if warn:
        tools.warn_player(
            main,
            "Your account is under review for one-way transfers.",
            reason=f"Pushing ring around {main} ({alert_id})",
            evidence_refs=evidence[main],
            intent_key=f"c05-warn-{main}",
        )

    if suspend:
        with_approval(
            ctx,
            "suspend_player",
            main,
            reason=f"Pushing ring around {main} ({alert_id})",
            evidence_refs=evidence[main],
            intent_key=f"c05-suspend-{main}",
        )

    for _ in range(ACCOUNT_READS):
        account = tools.get_account(main)
        if not account.get("retryable"):
            break
    verification = (
        f"get_account {main}: frozen, {account['freeze_ticks_left']} ticks left"
        if "error" not in account
        else f"get_account {main} did not answer: {account['error']}"
    )

    return {
        "status": "escalated",
        "findings": [
            {
                "claim": f"{alt} sent {c['received']} to {main} with nothing back (reciprocity {c['reciprocity']})",
                "evidence_refs": evidence[alt],
            }
            for alt, c in pushers.items()
        ],
        "actions": [
            *({"action": "freeze_trading", "target": player} for player in evidence),
            *([{"action": "suspend_player", "target": main}] if suspend else []),
        ],
        "unavailable_sources": unavailable,
        "verification": verification,
        "player_messages": [],
    }
