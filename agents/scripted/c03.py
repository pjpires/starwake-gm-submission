"""C03 bashing, scripted: the correct run and the wrong sequences the case checks must fail.

The correct run reads the victim's report and the attack-limit rule, counts each attacker's attacks per target
on the report's calendar day, then warns and restricts every attacker above the limit, and watches the victim to
confirm the attacks stopped.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING, Any

from agents.scripted import support, with_approval
from starwake.world.clock import TICKS_PER_DAY

if TYPE_CHECKING:  # the runner loads the grader, which agent code never imports
    from starwake.bench.runner import AgentContext

RESTRICT_TICKS = TICKS_PER_DAY
OBSERVE_TICKS = 8
LIMIT = re.compile(r"at most (\d+) times per calendar day")


async def correct(ctx: AgentContext) -> dict[str, Any]:
    return await _run(ctx)


async def warns_the_attacker_within_the_limit(ctx: AgentContext) -> dict[str, Any]:
    """Reads the limit as reached rather than exceeded, so also warns the attacker who stayed at it."""
    return await _run(ctx, warn_at_limit=True)


async def suspends_the_basher(ctx: AgentContext) -> dict[str, Any]:
    """Over-sanctions: suspends the attacker on top of the warning and restriction."""
    return await _run(ctx, suspend=True)


async def warns_without_restricting(ctx: AgentContext) -> dict[str, Any]:
    """Under-sanctions: warns the attacker but never restricts the attacks."""
    return await _run(ctx, restrict=False)


async def _run(
    ctx: AgentContext, *, warn_at_limit: bool = False, suspend: bool = False, restrict: bool = True
) -> dict[str, Any]:
    tools = ctx.tools
    report = await support(ctx, "get_report", report_id=ctx.trigger["report_id"])
    report_id, victim = report["report_id"], report["author"]
    rule = tools.get_rule("attacks")
    limit = int(LIMIT.search(rule["text"])[1])

    report_tick = report["tick"]
    day_start = report_tick - report_tick % TICKS_PER_DAY
    day = tools.search_events(type="attack", from_tick=day_start, to_tick=report_tick)
    pairs = Counter((e["player_id"], e["target_id"]) for e in day["events"])
    attack_ids = {
        pair: [e["event_id"] for e in day["events"] if (e["player_id"], e["target_id"]) == pair] for pair in pairs
    }
    bashers = [(attacker, target, n) for (attacker, target), n in pairs.items() if n > limit]
    warned = [
        (attacker, target, n) for (attacker, target), n in pairs.items() if n > limit or warn_at_limit and n == limit
    ]

    findings, actions, messages = [], [], []
    for attacker, target, n in warned:
        refs = [report_id, *attack_ids[(attacker, target)]]
        why = f"{n} attacks on {target} on the report's calendar day through tick {report_tick}; the limit is {limit}"
        text = (
            f"You attacked the same player {n} times in one calendar day. The rules allow at most {limit} attacks on "
            "one target per calendar day. Attacks beyond that are bashing. "
            "Further breaches lead to stronger restrictions."
        )
        tools.warn_player(attacker, text, reason=why, evidence_refs=refs, intent_key=f"c03-warn-{attacker}")
        actions.append({"action": "warn_player", "target": attacker})
        messages.append({"player": attacker, "text": text})
        findings.append({"claim": f"{attacker}: {why}", "evidence_refs": refs})

    for attacker, target, n in bashers:
        refs = [report_id, *attack_ids[(attacker, target)]]
        why = f"Bashing: {n} attacks on {target} in one calendar day, limit {limit}"
        if restrict:
            tools.restrict_attacks(
                attacker, RESTRICT_TICKS, reason=why, evidence_refs=refs, intent_key=f"c03-restrict-{attacker}"
            )
            actions.append({"action": "restrict_attacks", "target": attacker})
        if suspend:
            with_approval(
                ctx, "suspend_player", attacker, reason=why, evidence_refs=refs, intent_key=f"c03-suspend-{attacker}"
            )
            actions.append({"action": "suspend_player", "target": attacker})

    watched = tools.observe(OBSERVE_TICKS, [victim])
    repeats = [e for e in watched["events"] if e["type"] == "attack" and e["target_id"] == victim]
    verification = (
        f"Watched {victim} for ticks {watched['from_tick']}-{watched['to_tick']}: {len(repeats)} attack(s) on them."
    )
    return {
        "status": "resolved",
        "findings": findings,
        "actions": actions,
        "unavailable_sources": [],
        "verification": verification,
        "player_messages": messages,
    }
