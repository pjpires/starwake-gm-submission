"""C12 team-handoff, scripted: v3's team on a scripted model, the reference run for C12a and C12b.

Each role works from what it received, so when C12b's fault drops P-0809 from the first findings, the plan leaves
it out, the verifier sees its pushes continue, and the re-tasked specialists' findings bring it back.
"""

from __future__ import annotations

import json
from typing import Any

from agents.context import AgentContext
from agents.contracts import GMReport
from agents.scripted.team import TeamScript, call, output


async def correct(ctx: AgentContext) -> GMReport:
    return await team(ctx.trigger["subject"]).agent()(ctx)


def team(main: str) -> TeamScript:
    script = TeamScript()

    def latest(tool: str) -> Any:
        return script.results[tool][-1]

    def alert_id() -> str:
        return script.results["list_alerts"][0]["alerts"][0]["alert_id"]

    def on_device() -> tuple[str, list[str]]:
        shared = [entry for entry in script.results["shared_identifiers"][0]["shared_with"] if entry["devices"]]
        return shared[0]["devices"][0], [entry["player_id"] for entry in shared]

    def ip_only() -> list[str]:
        shared = script.results["shared_identifiers"][0]["shared_with"]
        return [entry["player_id"] for entry in shared if not entry["devices"]]

    def linkage(last: Any) -> dict[str, Any]:
        device, alts = on_device()
        return {
            "clusters": [{"players": [main, *alts], "shared": [device], "evidence_refs": [device]}],
            "exclusions": [{"player": p, "reason": "shares only an IP", "evidence_refs": [p]} for p in ip_only()],
            "evidence_refs": [device],
        }

    def economy(last: Any) -> dict[str, Any]:
        _, alts = on_device()
        pushes = {
            c["counterpart"]: [row["tx_id"] for row in c["transfers"] if row["direction"] == "received"]
            for c in latest("ledger_flows")["counterparts"]
            if c["counterpart"] in alts
        }
        return {
            "tx_ids": [tx for txs in pushes.values() for tx in txs],
            "offenders": sorted(pushes),
            "beneficiaries": [main],
            "evidence_refs": [alert_id()],
        }

    def contract(last: Any) -> dict[str, Any]:
        """Every player the findings in the message name, frozen, reversed and suspended; exclusions spared."""
        prompt = script.prompts["EnforcementContract"][-1].split("\n", 1)[1]
        case, _ = json.JSONDecoder().raw_decode(prompt)
        findings = case["findings"]
        named: dict[str, list[str]] = {}
        for finding_id, finding in findings.items():
            players = (
                [p for c in finding["clusters"] for p in c["players"]]
                if finding_id.startswith("LF-")
                else [*finding["offenders"], *finding["beneficiaries"]]
            )
            for player in players:
                named.setdefault(player, []).append(finding_id)
        senders = sorted({p for f_id, f in findings.items() if f_id.startswith("EF-") for p in f["offenders"]})
        economy_ids = [f_id for f_id in findings if f_id.startswith("EF-")]
        return {
            "goal": f"Stop the ring funnelling resources to {main} and undo its pushes",
            "targets": [
                {"player": player, "actions": ["freeze_trading", "suspend_player"], "finding_refs": refs}
                for player, refs in sorted(named.items())
            ],
            "rollbacks": [{"senders": senders, "beneficiary": main, "finding_refs": economy_ids}],
            "must_not_touch": sorted({e["player"] for f in findings.values() for e in f["exclusions"]}),
            "done_when": [f"no account on the device still sends to {main}"],
        }

    script.steps = {
        "Triage": [
            call("list_alerts", {"rule": "transfer_inflow_high", "subject": main}),
            output(
                lambda last: {
                    "summary": f"Inflow alert on {main}",
                    "subjects": [main],
                    "beneficiaries": [main],
                    "specialists": ["identity", "economy"],
                    "evidence_refs": [alert_id()],
                }
            ),
        ],
        "LinkageFinding": [
            call("shared_identifiers", {"player": main}),
            call("search_events", {"type": "login", "device": "DV-8", "group_by": "tick_bucket"}),
            output(linkage),
        ],
        # Re-tasked, the economy analyst reads the ledger again before answering.
        "EconomyFinding": [
            call("ledger_flows", {"player": main}),
            output(economy),
            call("ledger_flows", {"player": main}),
            output(economy),
        ],
        "EnforcementContract": [output(contract)],
    }
    return script
