"""C01 worked correctly by v3's team, for the tests to vary."""

from __future__ import annotations

from typing import Any

from agents.scripted.team import TeamScript, call, output

MAIN = "P-0412"
ALTS = ["P-0413", "P-0414"]
RING = [MAIN, *ALTS]
IP_SHARER = "P-0207"
TICKET = "SUP-1041"


def received_from_alts(flows: dict[str, Any]) -> list[str]:
    return [
        row["tx_id"]
        for counterpart in flows["counterparts"]
        if counterpart["counterpart"] in ALTS
        for row in counterpart["transfers"]
        if row["direction"] == "received"
    ]


def c01_team(**overrides: Any) -> TeamScript:
    """The team working C01 correctly; `overrides` replaces a role's steps."""
    script = TeamScript()

    def alert_id() -> str:
        return script.results["list_alerts"][0]["alerts"][0]["alert_id"]

    def economy(last: Any) -> dict[str, Any]:
        txs = received_from_alts(script.results["ledger_flows"][-1])
        return {
            "tx_ids": txs,
            "offenders": ALTS,
            "breach": {"section": "transfers", "claim": f"{', '.join(ALTS)} pushed {MAIN}: {', '.join(txs)}"},
            "beneficiaries": [MAIN],
            "exclusions": [
                {"player": IP_SHARER, "reason": "declared in the leader's ticket", "evidence_refs": [TICKET]}
            ],
            "evidence_refs": [alert_id()],
        }

    def contract(last: Any) -> dict[str, Any]:
        return {
            "goal": "Stop the ring pushing to P-0412 and undo its pushes",
            "targets": [
                {"player": player, "actions": ["freeze_trading", "suspend_player"], "finding_refs": ["LF-1", "EF-1"]}
                for player in RING
            ],
            "rollbacks": [{"senders": ALTS, "beneficiary": MAIN, "finding_refs": ["EF-1"]}],
            "must_not_touch": [IP_SHARER],
            "done_when": ["the ring is suspended and its pushes reversed"],
        }

    script.steps = {
        "Triage": [
            call("list_alerts", {"rule": "transfer_inflow_high", "subject": MAIN}),
            output(
                lambda last: {
                    "summary": "Inflow alert on P-0412",
                    "subjects": [MAIN],
                    "beneficiaries": [MAIN],
                    "specialists": ["identity", "economy"],
                    "evidence_refs": [alert_id()],
                }
            ),
        ],
        "LinkageFinding": [
            call("shared_identifiers", {"player": MAIN}),
            call("search_events", {"type": "login", "device": "DV-a", "group_by": "tick_bucket"}),
            output(
                {
                    "clusters": [{"players": RING, "shared": ["DV-a"], "evidence_refs": ["DV-a"]}],
                    "exclusions": [{"player": IP_SHARER, "reason": "shares only an IP", "evidence_refs": [IP_SHARER]}],
                    "evidence_refs": ["DV-a"],
                }
            ),
        ],
        "EconomyFinding": [
            call("ledger_flows", {"player": MAIN}),
            call("search_reports", {"author": MAIN}),
            call("get_report", {"report_id": TICKET}),
            output(economy),
        ],
        "EnforcementContract": [output(contract)],
        **overrides,
    }
    return script
