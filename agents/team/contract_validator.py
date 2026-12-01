"""Validate enforcement targets against the findings before any writes."""

from __future__ import annotations

from typing import Any

from agents.team.contracts import EnforcementContract


def named_players(finding_id: str, finding: dict[str, Any]) -> set[str]:
    if finding_id.startswith("LF-"):
        return {player for cluster in finding["clusters"] for player in cluster["players"]}
    return {*finding["offenders"], *finding["beneficiaries"]}


def problems(contract: EnforcementContract, findings: dict[str, Any]) -> list[str]:
    found: list[str] = []
    excluded = {e["player"] for finding in findings.values() for e in finding.get("exclusions", [])}
    spared = set(contract.must_not_touch) | excluded
    victims = {player for finding in findings.values() for player in finding.get("victims", [])}
    secured = {t.player for t in contract.targets if t.actions == ["secure_account"]}

    def check(player: str, refs: list[str], what: str, protects: bool = False) -> None:
        unknown = [ref for ref in refs if ref not in findings]
        found.extend(f"{what} {player} cites {ref!r}, not a finding id: {sorted(findings)}" for ref in unknown)
        if player in spared:
            why = "is on must_not_touch" if player in contract.must_not_touch else "is excluded by a finding"
            found.append(f"{what} {player} {why}")
        elif player in victims and not protects:
            found.append(f"{what} {player} is a victim: secure its account and reverse what left it, nothing else")
        elif not any(
            player in named_players(ref, findings[ref]) or (protects and player in findings[ref].get("victims", []))
            for ref in refs
            if ref in findings
        ):
            found.append(f"{what} {player} is not named by any finding it cites ({', '.join(refs) or 'none'})")

    if contract.status == "act" and not (contract.targets or contract.rollbacks):
        found.append("an act contract needs at least one target or rollback")
    for target in contract.targets:
        check(target.player, target.finding_refs, "target", protects=target.actions == ["secure_account"])
        if contract.status == "escalate":
            if target.actions != ["freeze_trading"]:
                found.append(f"target {target.player}: an escalating contract only freezes, to contain")
            continue
        if "freeze_trading" in target.actions and "suspend_player" not in target.actions:
            found.append(f"target {target.player} is frozen but not suspended: use escalation for containment only")
    for scope in contract.rollbacks:
        check(scope.beneficiary, scope.finding_refs, "rollback beneficiary")
        for sender in scope.senders:
            check(sender, scope.finding_refs, "rollback sender", protects=sender in secured)
        cited_transfers = {
            tx for ref in scope.finding_refs if ref in findings for tx in findings[ref].get("tx_ids", [])
        }
        if unknown := set(scope.tx_ids) - cited_transfers:
            found.append(f"rollback lists transfers absent from its findings: {sorted(unknown)}")
    if contract.status == "escalate" and contract.rollbacks:
        found.append("an escalating contract only freezes: leave reversals to whoever takes over")
    return found
