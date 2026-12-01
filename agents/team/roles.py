"""Specialist roles and their output checks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from agents.builder import GMDeps, Role
from agents.team import prompts
from agents.team.contracts import EconomyFinding, LinkageFinding, RemediationFinding

# Each specialist run may spend a fifth of the run's tool calls, so investigation leaves enforcement its share.
SPECIALIST_SHARE = 0.2


def received_check[T: BaseModel](ids: Callable[[T], list[str]]) -> Callable[[GMDeps, T, int], list[str]]:
    def check(deps: GMDeps, output: T, step: int) -> list[str]:
        return deps.unreceived(ids(output), "id", step)

    return check


def _consistent(named: Callable[[Any], set[str]]) -> Callable[[GMDeps, Any, int], list[str]]:
    """A finding may not both name a player and exclude it."""

    def check(deps: GMDeps, output: Any, step: int) -> list[str]:
        both = sorted(named(output) & {exclusion.player for exclusion in output.exclusions})
        return [f"{player} is both named and excluded; keep it in one place" for player in both]

    return check


def _both(*checks: Callable[[GMDeps, Any, int], list[str]]) -> Callable[[GMDeps, Any, int], list[str]]:
    return lambda deps, output, step: [problem for check in checks for problem in check(deps, output, step)]


def _linkage_ids(finding: LinkageFinding) -> list[str]:
    return [
        *finding.evidence_refs,
        *(
            value
            for cluster in finding.clusters
            for value in (*cluster.players, *cluster.shared, *cluster.evidence_refs)
        ),
        *(value for exclusion in finding.exclusions for value in (exclusion.player, *exclusion.evidence_refs)),
    ]


def _economy_ids(finding: EconomyFinding) -> list[str]:
    return [
        *finding.evidence_refs,
        *finding.tx_ids,
        *finding.offenders,
        *finding.beneficiaries,
        *finding.victims,
        *(value for exclusion in finding.exclusions for value in (exclusion.player, *exclusion.evidence_refs)),
    ]


IDENTITY = Role(
    "LinkageFinding",
    prompts.IDENTITY_PROMPT,
    LinkageFinding,
    ("shared_identifiers", "search_events", "get_account", "get_rule"),
    check=_both(received_check(_linkage_ids), _consistent(lambda f: {p for c in f.clusters for p in c.players})),
    share=SPECIALIST_SHARE,
)


def _remediation_ids(finding: RemediationFinding) -> list[str]:
    named = [value for value in (finding.change_id, finding.flag) if value]
    return [*finding.evidence_refs, *named, *finding.unrelated]


REMEDIATION = Role(
    "RemediationFinding",
    prompts.REMEDIATION_PROMPT,
    RemediationFinding,
    ("get_flag", "list_config_changes", "audit_economy", "search_events", "get_rule"),
    check=received_check(_remediation_ids),
    share=SPECIALIST_SHARE,
)
ECONOMY = Role(
    "EconomyFinding",
    prompts.ECONOMY_PROMPT,
    EconomyFinding,
    (
        "ledger_flows",
        "get_transaction",
        "audit_economy",
        "search_events",
        "get_rule",
    ),
    support=True,
    check=_both(received_check(_economy_ids), _consistent(lambda f: {*f.offenders, *f.beneficiaries})),
    share=SPECIALIST_SHARE,
)
