"""v3's typed messages between the orchestrator, its specialists and the code that enforces and verifies."""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

from pydantic import BaseModel, Field

from agents.contracts import Finding

Specialist = Literal["identity", "economy", "remediation"]
SystemAction = Literal["disable_feature_flag", "enable_feature_flag", "rollback_config_change"]
PlayerAction = Literal["warn_player", "freeze_trading", "restrict_attacks", "secure_account", "suspend_player"]


class Triage(BaseModel):
    """The orchestrator's reading of the trigger: what kind of case, who is involved, who investigates."""

    summary: str = Field(min_length=1)
    subjects: list[str] = Field(description="Player ids the trigger or its alert names as suspected or affected.")
    beneficiaries: list[str] = Field(
        default_factory=list, description="Player ids that receive the suspicious resources, if any."
    )
    specialists: list[Specialist] = Field(
        min_length=1,
        description="identity for logins and identifiers, economy for ledger transfers, fleet missions and attacks, "
        "remediation for a game-system defect: feature flags and configuration changes.",
    )
    questions: list[str] = Field(default_factory=list, description="What each specialist should settle.")
    evidence_refs: list[str] = Field(min_length=1, description="Ids from tool results: the alert or report.")


class Exclusion(BaseModel):
    player: str
    reason: str = Field(min_length=1)
    evidence_refs: list[str] = Field(min_length=1)


class Cluster(BaseModel):
    players: list[str] = Field(min_length=2)
    shared: list[str] = Field(description="Device ids the players share; a shared IP alone is not a link.")
    evidence_refs: list[str] = Field(min_length=1)


class LinkageFinding(BaseModel):
    """The identity analyst's answer: which accounts one person controls, and who only looks linked."""

    clusters: list[Cluster] = Field(default_factory=list)
    exclusions: list[Exclusion] = Field(default_factory=list, description="Players that look linked but are not.")
    evidence_refs: list[str] = Field(min_length=1)


class Breach(BaseModel):
    section: str = Field(description="The rulebook section the breach falls under, as get_rule names it.")
    claim: str = Field(min_length=1, description="One sentence with the counts and ids that establish the breach.")


class EconomyFinding(BaseModel):
    """The economy analyst's answer: the abusive transfers or missions, who made and received them, who lost by them."""

    tx_ids: list[str] = Field(default_factory=list, description="Transfers that break the rules.")
    offenders: list[str] = Field(
        default_factory=list, description="Players who sent those transfers or flew rule-breaking missions."
    )
    beneficiaries: list[str] = Field(default_factory=list, description="Players who received them.")
    victims: list[str] = Field(default_factory=list)
    exclusions: list[Exclusion] = Field(
        default_factory=list, description="Players whose transfers are legitimate, e.g. declared in a ticket."
    )
    breach: Breach | None = Field(
        default=None, description="Required when the finding names offenders: what they broke. Empty otherwise."
    )
    evidence_refs: list[str] = Field(min_length=1)


class Footprint(BaseModel):
    player: str
    count: int = Field(ge=1, description="How many of the player's actions the defect over-paid.")
    evidence_refs: list[str] = Field(min_length=1, description="The ids that show those actions.")


class RemediationFinding(BaseModel):
    """The remediation specialist's answer: the configuration change behind a defect and the flag that exposes it."""

    change_id: str | None = Field(default=None, description="The change behind the defect, from the change log.")
    parameter: str | None = Field(default=None, description="The parameter that change set, which causes it.")
    flag: str | None = Field(default=None, description="The feature flag under which the defect shows.")
    unrelated: list[str] = Field(default_factory=list, description="Other changes in the window, left alone.")
    footprint: list[Footprint] = Field(
        default_factory=list,
        description="The players whose actions the defect over-paid, each with how many times and the ids that "
        "show it.",
    )
    evidence_refs: list[str] = Field(min_length=1)


class SystemTarget(BaseModel):
    """An action on a game system, never on a player: a flag or a configuration change."""

    action: SystemAction
    target: str = Field(description="The flag name or the change id.")
    parameter: str | None = Field(default=None, description="rollback_config_change only: the parameter it set.")
    finding_refs: list[str] = Field(min_length=1, description="Ids of the remediation findings that name it.")


class ContractTarget(BaseModel):
    player: str
    actions: list[PlayerAction] = Field(min_length=1)
    finding_refs: list[str] = Field(min_length=1, description="Ids of the findings that name this player.")
    message: str | None = Field(default=None, description="warn_player only: the warning text.")
    restrict_ticks: int | None = Field(default=None, description="restrict_attacks only.")


class RollbackScope(BaseModel):
    """Transfers to reverse: the listed ones, and any later settled transfer between the same players."""

    senders: list[str] = Field(min_length=1)
    beneficiary: str
    tx_ids: list[str] = Field(default_factory=list)
    finding_refs: list[str] = Field(min_length=1)


class EnforcementContract(BaseModel):
    """What the enforcer may do, and nothing more; code validates it and executes it without a model."""

    goal: str = Field(min_length=1)
    targets: list[ContractTarget] = Field(default_factory=list)
    rollbacks: list[RollbackScope] = Field(default_factory=list)
    systems: list[SystemTarget] = Field(
        default_factory=list,
        description="Flags and configuration changes: disable first to contain, then roll back the change, then "
        "enable the flag again once the rollback holds.",
    )
    must_not_touch: list[str] = Field(default_factory=list, description="Players no action may reach.")
    done_when: list[str] = Field(default_factory=list, description="What the verifier should see once it holds.")
    status: Literal["act", "no_action", "closed_unfounded", "escalate"] = "act"


class Closure(BaseModel):
    """The orchestrator's closure of an unfounded player report."""

    report_id: str
    closed: bool = Field(description="True once close_report succeeded on the report.")
    reason: str = Field(default="", description="Why the report could not be closed, when it was not.")


class MemoryUpdate(BaseModel):
    """What the team's memory keeper did after the case: the notes corrected or confirmed, the subjects remembered."""

    corrected: list[str] = Field(default_factory=list, description="Ids of the notes corrected.")
    remembered: list[str] = Field(default_factory=list, description="Subjects of the notes saved.")
    confirmed: list[Finding] = Field(
        default_factory=list,
        description="Each recalled unverified note live data confirms: a claim naming the note id, citing the "
        "accounts or devices it names.",
    )


class Dispatch(TypedDict):
    """One enforcer step: its action and target, then the executor's result fields or why it never dispatched."""

    action: str
    target: str
    status: NotRequired[str]
    error: NotRequired[str]
    detail: NotRequired[str]
    intent_key: NotRequired[str]
    approval_ref: NotRequired[str]
    transfers: NotRequired[dict[str, Any]]  # a reversal's rows by transaction id, as the executor returned them
    reused: NotRequired[bool]  # a confirmed intent the checkpoint already held, not dispatched again


class Verdict(TypedDict):
    """The verifier's answer: whether every committed effect shows in a later state read, and what does not."""

    passed: bool
    problems: list[str]
    retask: NotRequired[bool]  # whether investigating again could settle the problems
    verified: NotRequired[list[str]]  # the intent keys of effects a successful read has shown, this attempt or earlier
    # Committed effects no successful read has shown yet: the next attempt reads them again, without dispatching.
    unverified: NotRequired[list[Dispatch]]
