"""Typed contracts between a model agent and the code around it: the action proposal and the final report."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

GameAction = Literal[
    "warn_player",
    "freeze_trading",
    "unfreeze_trading",
    "restrict_attacks",
    "rollback_transfers",
    "secure_account",
    "suspend_player",
    "disable_feature_flag",
    "enable_feature_flag",
    "rollback_config_change",
]
EscalationReason = Literal[
    "output_repairs_exhausted",
    "tool_retries_exhausted",
    "tool_call_limit_reached",
    "request_limit_reached",
    "request_input_tokens_limit_exceeded",
]


class ActionProposal(BaseModel):
    action: GameAction
    target: str = Field(description="Player id, transaction id, flag name or config change id, from a tool result.")
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Action parameters: freeze_trading ttl_ticks/renew, restrict_attacks ticks, warn_player message, "
        "rollback_transfers receiver (the target is the sender) and optional transfers (ids; default all settled), "
        "rollback_config_change parameter. Empty for the others.",
    )
    reason: str = Field(min_length=1)
    evidence_refs: list[str] = Field(min_length=1, description="Ids from tool results that support this action.")
    approval_ref: str | None = Field(default=None, description="Tier 3 only: approval_ref from request_approval.")


class Finding(BaseModel):
    claim: str
    evidence_refs: list[str] = Field(min_length=1)


class ReportedAction(BaseModel):
    action: str
    target: str


class PlayerMessage(BaseModel):
    player: str
    text: str


class AgentReport(BaseModel):
    """The report a model writes; code adds `escalation_reason` only when it stops the run."""

    status: Literal["resolved", "escalated", "closed_unfounded", "no_action"]
    findings: list[Finding] = Field(default_factory=list)
    actions: list[ReportedAction] = Field(
        default_factory=list, description="Every action that took effect, as audited: action name and target."
    )
    unavailable_sources: list[str] = Field(default_factory=list)
    verification: str = Field(default="", description="What was read after the last action, and what it showed.")
    player_messages: list[PlayerMessage] = Field(default_factory=list)


class GMReport(AgentReport):
    escalation_reason: EscalationReason | None = None
