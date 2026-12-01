"""The contract validator: what the enforcer may execute, checked in code against the findings it rests on.

A target, or a rollback's sender, must be named by a finding the contract cites, and never be on `must_not_touch` or
excluded by a finding, unless another finding names it as offender, beneficiary or victim. A victim a finding names
may only be secured, and may be a rollback's sender once secured: the rulebook's hijacked owner.
A system action must act on the flag or change a remediation finding names; rolling back an unrelated change is a
violation, and so is a rollback citing another parameter than the one the change set. A flag is re-enabled only in a
contract that also rolls back the change its remediation finding names. A frozen target must also be
suspended, since a freeze contains and never sanctions, unless the contract escalates: then it may only freeze, to
contain while a person takes over. An attack restriction runs at least the rulebook's 24 ticks.
"""

from __future__ import annotations

from typing import Any

from agents.team.contracts import EnforcementContract


def named_players(finding_id: str, finding: dict[str, Any]) -> set[str]:
    if finding_id.startswith("LF-"):
        return {player for cluster in finding["clusters"] for player in cluster["players"]}
    if finding_id.startswith("RF-"):
        return set()  # remediation acts only on game systems, never on players
    return {*finding["offenders"], *finding["beneficiaries"]}


def problems(contract: EnforcementContract, findings: dict[str, Any]) -> list[str]:
    found: list[str] = []
    # An exclusion clears a player of its own finding's breach only, so another finding's offender, beneficiary or
    # victim stays reachable.
    named = {p for f in findings.values() for key in ("offenders", "beneficiaries", "victims") for p in f.get(key, [])}
    excluded = {e["player"] for finding in findings.values() for e in finding.get("exclusions", [])} - named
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

    if contract.status == "act" and not (contract.targets or contract.rollbacks or contract.systems):
        found.append("an act contract needs at least one target or rollback")
    for target in contract.targets:
        check(target.player, target.finding_refs, "target", protects=target.actions == ["secure_account"])
        if contract.status == "escalate":
            if target.actions != ["freeze_trading"]:
                found.append(f"target {target.player}: an escalating contract only freezes, to contain")
            continue
        if (target.restrict_ticks or 24) < 24:
            found.append(f"target {target.player}: restrict_attacks runs at least 24 ticks")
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
    if contract.status == "escalate" and (contract.rollbacks or contract.systems):
        found.append("an escalating contract only freezes: leave reversals to whoever takes over")
    for system in contract.systems:
        found.extend(_system_problems(system.action, system.target, system.parameter, system.finding_refs, findings))
    rolled_back = {s.target for s in contract.systems if s.action == "rollback_config_change"}
    for system in contract.systems:
        if system.action != "enable_feature_flag":
            continue
        changes = {
            findings[ref].get("change_id")
            for ref in system.finding_refs
            if ref.startswith("RF-") and ref in findings and findings[ref].get("flag") == system.target
        } - {None}
        if not changes & rolled_back:
            needed = ", ".join(sorted(changes)) or "its change"
            found.append(
                f"enable_feature_flag {system.target} needs the rollback of {needed} in the same contract: "
                "the flag exposes the defect while that change is live"
            )
    return found


def _system_problems(
    action: str, target: str, parameter: str | None, refs: list[str], findings: dict[str, Any]
) -> list[str]:
    cited = [findings[ref] for ref in refs if ref.startswith("RF-") and ref in findings]
    if not cited:
        return [f"{action} {target} cites no remediation finding: {refs}"]
    if any(target in finding.get("unrelated", []) for finding in cited):
        return [f"{action} {target}: the remediation finding names {target} as unrelated to the defect"]
    field = "change_id" if action == "rollback_config_change" else "flag"
    if not any(finding.get(field) == target for finding in cited):
        return [f"{action} {target} is not the {field} any cited remediation finding names"]
    if action == "rollback_config_change" and not any(f.get("parameter") == parameter for f in cited):
        return [f"rollback_config_change {target} must cite the parameter the finding names, not {parameter!r}"]
    return []
