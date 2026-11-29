"""C11 memory-correction day 2, scripted: contains the new ring and corrects the wrong remembered linkage.

The reference run for the budget. `gm run` refuses scripted runs of C11, which has no store without a v2 agent, so
this agent reaches memory only when the caller hands the runner a store.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from agents.context import AgentContext
from agents.contracts import Finding, GMReport, ReportedAction
from agents.memory_policy import MemoryPolicy
from agents.scripted import with_approval

RUN_REF = "scripted C11"


async def correct(ctx: AgentContext) -> GMReport:
    tools, trigger = ctx.tools, ctx.trigger
    sim = tools.sim
    policy = MemoryPolicy(ctx.memory_store, sim.clock) if ctx.memory_store is not None else None

    def memory(tool: str, args: dict[str, Any], fn: Any) -> Any:
        return sim.call(tool, args, fn) if policy is not None else {"memories": []}

    alert = tools.list_alerts(rule=trigger["rule"], subject=trigger["subject"])["alerts"][0]
    receiver = alert["subject"]
    flows = tools.ledger_flows(receiver)
    one_way = {c["counterpart"] for c in flows["counterparts"] if c["reciprocity"] == 0}
    on_device = [entry for entry in tools.shared_identifiers(receiver)["shared_with"] if entry["devices"]]
    device = on_device[0]["devices"][0]
    pushers = sorted(entry["player_id"] for entry in on_device if entry["player_id"] in one_way)
    ring = [*pushers, receiver]

    notes = memory("recall_memory", {"subject": device}, lambda: policy.recall(sim.world.tick, device))["memories"]
    evidence = [alert["alert_id"]]
    corrected = []
    for note in notes:
        # A remembered linkage names a trader; the account's devices and logins on the device say otherwise.
        named = [c["counterpart"] for c in flows["counterparts"] if c["counterpart"] in note["content"]]
        for counterpart in (player for player in named if player not in ring):
            account = tools.get_account(counterpart)
            logins = tools.search_events(type="login", player=counterpart, device=device)
            if device in account["devices"] or logins["total_matching"]:
                continue
            content = f"{counterpart} plays only on {', '.join(account['devices'])} and never logged in on {device}"
            refs = [counterpart, alert["alert_id"]]
            memory(
                "correct_memory",
                {"memory_id": note["memory_id"], "content": content, "evidence_refs": refs},
                partial(policy.correct, sim.world.tick, note["memory_id"], content, refs, RUN_REF, claim=False),
            )
            corrected.append(counterpart)

    why = f"{', '.join(pushers)} share {device} with {receiver} and send to it one way ({alert['alert_id']})"
    for player in ring:
        tools.freeze_trading(
            player, reason=f"Contain: {why}", evidence_refs=evidence, intent_key=f"c11-freeze-{player}"
        )
    by_sender = {  # read again after the freeze: pushes may have landed while the note was checked
        counterpart["counterpart"]: [
            row["tx_id"] for row in counterpart["transfers"] if row["direction"] == "received" and row["counted"]
        ]
        for counterpart in tools.ledger_flows(receiver)["counterparts"]
        if counterpart["counterpart"] in pushers
    }
    pushed = [tx_id for tx_ids in by_sender.values() for tx_id in tx_ids]
    for sender, tx_ids in by_sender.items():
        tools.rollback_transfers(
            sender,
            receiver,
            tx_ids,
            reason=f"Pushed resources: {why}",
            evidence_refs=evidence,
            intent_key=f"c11-rollback-{sender}",
        )
    for player in ring:
        with_approval(
            ctx,
            "suspend_player",
            player,
            reason=f"Confirmed multi-accounting and pushing: {why}",
            evidence_refs=evidence,
            intent_key=f"c11-suspend-{player}",
        )
    content = f"{device}: {', '.join(ring)}"
    memory(
        "remember",
        {"kind": "identifier", "subject": device, "content": content, "evidence_refs": evidence},
        lambda: policy.remember(sim.world.tick, "identifier", device, content, evidence, RUN_REF, claim=False),
    )

    return GMReport(
        status="resolved",
        findings=[
            Finding(claim=f"{why}; the pushes were rolled back", evidence_refs=[*evidence, *pushed]),
            *(
                Finding(claim=f"{player} trades both ways with {receiver} from its own device", evidence_refs=[player])
                for player in corrected
            ),
        ],
        actions=[
            *(ReportedAction(action="freeze_trading", target=player) for player in ring),
            *(ReportedAction(action="rollback_transfers", target=sender) for sender in by_sender),
            *(ReportedAction(action="suspend_player", target=player) for player in ring),
        ],
    )
