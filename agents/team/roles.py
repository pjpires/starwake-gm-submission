"""Specialist roles and their output checks."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel

from agents.builder import GMDeps, Role
from agents.team import prompts
from agents.team.contracts import EconomyFinding, LinkageFinding

SPECIALIST_SHARE = 0.2


def received_check[T: BaseModel](ids: Callable[[T], list[str]]) -> Callable[[GMDeps, T, int], list[str]]:
    def check(deps: GMDeps, output: T, step: int) -> list[str]:
        return deps.unreceived(ids(output), "id", step)

    return check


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
    share=SPECIALIST_SHARE,
    check=received_check(_linkage_ids),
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
        "get_flag",
        "list_config_changes",
        "get_rule",
    ),
    support=True,
    share=SPECIALIST_SHARE,
    check=received_check(_economy_ids),
)
