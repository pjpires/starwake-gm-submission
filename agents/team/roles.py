"""Specialist roles and their output checks."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from agents import hooks
from agents.builder import GMDeps, Role
from agents.team import prompts
from agents.team.contracts import EconomyFinding, LinkageFinding, MemoryUpdate, RemediationFinding
from starwake.ops.tools import load_rulebook

# Each specialist run may spend a fifth of the run's tool calls, so investigation leaves enforcement its share.
SPECIALIST_SHARE = 0.2
# A review weighs findings already in hand, so it gets only a few calls to re-check what they change.
REVIEW_SHARE = 0.05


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


def _disjoint(deps: GMDeps, finding: EconomyFinding, step: int) -> list[str]:
    """No enforcement contract can both sanction and make whole the same player."""
    both = sorted(set(finding.offenders) & set(finding.victims))
    return [f"{player} is both an offender and a victim; keep it in one list" for player in both]


def _breach(deps: GMDeps, finding: EconomyFinding, step: int) -> list[str]:
    """The planner cannot read events or the ledger, so a finding that names offenders must say what they broke."""
    if finding.offenders and finding.breach is None:
        return [
            "name the breach: the rulebook section the offenders broke and one sentence with the counts and ids "
            "that establish it"
        ]
    if finding.breach is None:
        return []
    if not finding.offenders:
        return ["leave breach empty: the finding names no offenders"]
    if finding.breach.section not in (sections := load_rulebook()):
        return [f"breach section {finding.breach.section!r} is not a rulebook section: {', '.join(sections)}"]
    return []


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
    footprint = [value for entry in finding.footprint for value in (entry.player, *entry.evidence_refs)]
    return [*finding.evidence_refs, *named, *finding.unrelated, *footprint]


def _memory_check(deps: GMDeps, update: MemoryUpdate, step: int) -> list[str]:
    """v2's guard on the report, on the memory keeper's answer: no recalled unverified note is left unchecked. A
    note is corrected, or confirmed by a claim naming it that cites an account or device it names (any evidence, for
    a note that names none)."""
    problems = deps.unreceived([ref for f in update.confirmed for ref in f.evidence_refs], "id", step)
    for note_id, content in deps.unverified.items():
        if note_id in deps.corrected:
            continue
        named = re.compile(rf"(?<![\w-]){re.escape(note_id)}(?![\w-])")
        subjects = set(hooks.NOTE_IDS.findall(content))
        if any(
            named.search(f.claim) and (subjects & set(f.evidence_refs) if subjects else f.evidence_refs)
            for f in update.confirmed
        ):
            continue
        problems.append(
            f"you recalled unverified note {note_id} ({content!r}): check it against live data on the accounts and "
            "devices it names. If the data contradicts it, call correct_memory; if it confirms it, list it under "
            "confirmed, citing those accounts or devices"
        )
    return problems


MEMORY = Role(
    "MemoryUpdate",
    prompts.MEMORY_KEEPER_PROMPT,
    MemoryUpdate,
    ("get_account", "shared_identifiers", "search_events"),
    writes=("remember", "correct_memory"),
    share=0.1,
    check=_memory_check,
)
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
    check=_both(
        received_check(_economy_ids),
        _consistent(lambda f: {*f.offenders, *f.beneficiaries}),
        _disjoint,
        _breach,
    ),
    share=SPECIALIST_SHARE,
)
