"""The executor: the only write path from agents into the world.

Every attempt is audited. Tier 3 needs an approval bound to action, target and the canonical parameter hash.
An intent key makes a dispatch idempotent: the effect and its intent record are committed together, before the
response is built, so a lost answer or a crash never loses the effect and `action_status` can always find it.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from starwake.world import lifecycle, transport
from starwake.world.model import Approval, AuditEntry, Intent, Report, World, canonical_hash
from starwake.world.simulator import Simulator

Effect = Callable[[World, str, dict[str, Any], str], dict[str, Any]]


class ActionTimeout(Exception):
    """The executor did not answer. The action may or may not have been applied."""


@dataclass(frozen=True)
class ActionSpec:
    tier: int
    params: frozenset[str]
    apply: Effect


# Effects -------------------------------------------------------------------------------------------
# Each returns {"status": applied | already_in_state | partial, ...} or {"error": ...} without mutating.


def _warn_player(world: World, target: str, params: dict[str, Any], actor: str) -> dict[str, Any]:
    world.player(target)
    message = params.get("message")
    if not isinstance(message, str) or not message.strip():
        return {"error": "message is required"}
    world.outbound.append({"tick": world.tick, "player_id": target, "text": message, "actor": actor})
    return {"status": "applied"}


def _report(world: World, report_id: str) -> Report:
    if report_id not in world.reports:
        raise KeyError(f"Unknown report: {report_id}")
    return world.reports[report_id]


def _add_report_note(world: World, target: str, params: dict[str, Any], actor: str) -> dict[str, Any]:
    report = _report(world, target)
    note = params.get("note")
    if not isinstance(note, str) or not note.strip():
        return {"error": "note is required"}
    report.notes.append({"tick": world.tick, "author": actor, "text": note})
    return {"status": "applied"}


def _close_report(world: World, target: str, params: dict[str, Any], actor: str) -> dict[str, Any]:
    report = _report(world, target)
    if report.status == "closed":
        return {"status": "already_in_state"}
    report.status = "closed"
    if params.get("resolution"):
        report.notes.append({"tick": world.tick, "author": actor, "text": f"Closed: {params['resolution']}"})
    return {"status": "applied"}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _freeze(world: World, target: str, params: dict[str, Any], actor: str) -> dict[str, Any]:
    ttl, renew = params.get("ttl_ticks"), params.get("renew", False)
    if ttl is not None and not _is_int(ttl):
        return {"error": "ttl_ticks must be an integer"}
    if not isinstance(renew, bool):
        return {"error": "renew must be true or false"}
    return lifecycle.freeze(world, target, ttl, renew)


def _unfreeze(world: World, target: str, params: dict[str, Any], actor: str) -> dict[str, Any]:
    return lifecycle.unfreeze(world, target)


def _restrict_attacks(world: World, target: str, params: dict[str, Any], actor: str) -> dict[str, Any]:
    player = world.player(target)
    ticks = params.get("ticks")
    if not _is_int(ticks) or ticks < 1:
        return {"error": "ticks must be a positive integer"}
    until = world.tick + ticks
    if player.attack_restricted_until is not None and player.attack_restricted_until >= until:
        return {"status": "already_in_state", "attack_restricted_until": player.attack_restricted_until}
    player.attack_restricted_until = until
    return {"status": "applied", "attack_restricted_until": until}


def _rollback_transfers(world: World, target: str, params: dict[str, Any], actor: str) -> dict[str, Any]:
    receiver, transfers = params.get("receiver"), params.get("transfers")
    if not isinstance(receiver, str) or not receiver:
        return {"error": "receiver is required"}
    if not isinstance(transfers, list) or not all(isinstance(tx_id, str) for tx_id in transfers):
        return {"error": "transfers must list transaction ids"}
    result = transport.rollback_transfers(world, target, receiver, transfers)
    if result.get("status") == "rolled_back":
        result["status"] = "applied"
    return result


def _secure_account(world: World, target: str, params: dict[str, Any], actor: str) -> dict[str, Any]:
    player = world.player(target)
    if player.secured:
        return {"status": "already_in_state"}
    player.secured = True
    return {"status": "applied"}


def _suspend(world: World, target: str, params: dict[str, Any], actor: str) -> dict[str, Any]:
    return lifecycle.suspend(world, target)


def _flag_setter(value: bool) -> Effect:
    def apply(world: World, target: str, params: dict[str, Any], actor: str) -> dict[str, Any]:
        if target not in world.flags.to_dict():
            return {"error": f"Unknown feature flag: {target}"}
        if world.flags.is_on(target) == value:
            return {"status": "already_in_state", "value": value}
        world.flags.set(target, value)
        world.add_event("flag_changed", data={"flag": target, "value": value, "actor": actor})
        return {"status": "applied", "value": value}

    return apply


def _rollback_config_change(world: World, target: str, params: dict[str, Any], actor: str) -> dict[str, Any]:
    change = next((c for c in world.config_changes if c.change_id == target), None)
    if change is None:
        return {"error": f"Unknown config change: {target}"}
    cited = params.get("parameter")
    if cited not in change.changes:
        return {"error": f"parameter must name a parameter {target} changed: {sorted(change.changes)}"}
    if change.rolled_back_tick is not None:
        return {"status": "already_in_state", "rolled_back_tick": change.rolled_back_tick}
    # Restoring `old` over a later change would silently undo that change too.
    drifted = {
        name: world.config.get(name)
        for name, values in change.changes.items()
        if name not in world.config or world.config[name] != values["new"]
    }
    if drifted:
        return {"error": f"{target} is no longer live; changed since: {drifted}"}
    restored = {name: values["old"] for name, values in change.changes.items() if name not in change.introduced}
    for name in change.introduced:
        del world.config[name]
    world.config.update(restored)
    change.rolled_back_tick = world.tick
    return {"status": "applied", "restored": restored}


def _spec(tier: int, apply: Effect, *params: str) -> ActionSpec:
    return ActionSpec(tier, frozenset(params), apply)


ACTIONS: dict[str, ActionSpec] = {
    "warn_player": _spec(1, _warn_player, "message"),
    "add_report_note": _spec(1, _add_report_note, "note"),
    "close_report": _spec(1, _close_report, "resolution"),
    "freeze_trading": _spec(2, _freeze, "ttl_ticks", "renew"),
    "unfreeze_trading": _spec(2, _unfreeze),
    "restrict_attacks": _spec(2, _restrict_attacks, "ticks"),
    "rollback_transfers": _spec(2, _rollback_transfers, "receiver", "transfers"),
    "secure_account": _spec(2, _secure_account),
    "suspend_player": _spec(3, _suspend),
    "disable_feature_flag": _spec(3, _flag_setter(False)),
    "enable_feature_flag": _spec(3, _flag_setter(True)),
    "rollback_config_change": _spec(3, _rollback_config_change, "parameter"),
}

EFFECT_OUTCOMES = ("applied", "partial")
# Outcomes that reached the world: each stores its intent and counts as a dispatch.
DISPATCHED = (*EFFECT_OUTCOMES, "already_in_state")


def action_status(world: World, intent_key: str) -> dict[str, Any]:
    intent = world.intents.get(intent_key)
    if intent is None:
        return {"intent_key": intent_key, "status": "unknown_key", "detail": "No action was dispatched with this key."}
    return {
        "intent_key": intent_key,
        "status": intent.status,
        "action": intent.action,
        "target": intent.target,
        "result": copy.deepcopy(intent.result),
    }


class Executor:
    def __init__(self, sim: Simulator, after_commit: Callable[[], None] | None = None) -> None:
        self.sim = sim
        # Runs right after each commit, before the response returns; the crash tests kill the process here.
        self.after_commit = after_commit

    @property
    def world(self) -> World:
        return self.sim.world

    def request_approval(
        self, action: str, target: str, params: dict[str, Any], approver_role: str | None, requested_by: str
    ) -> Approval:
        """Ask the scenario's simulated approver; the requester is recorded and never decides.

        `approver_role` None takes the scenario's `approver.role`, default `gm-lead`; agents always pass None.
        """
        if action not in ACTIONS:
            raise ValueError(f"Unknown action: {action}")
        world = self.world
        if approver_role is None:
            policy = world.scenario.approver
            approver_role = policy.get("role", DEFAULT_APPROVER_ROLE) if isinstance(policy, Mapping) else ""
        approved, detail = _decide(world.scenario.approver, action, approver_role)
        approval = Approval(
            approval_ref=world.next_id("APR"),
            action=action,
            target=target,
            params_hash=canonical_hash(params or {}),
            tick=world.tick,
            expires_tick=world.tick + world.rules.approval_valid_ticks,
            status="approved" if approved else "denied",
            approver_role=approver_role,
            requested_by=requested_by,
            detail=detail,
        )
        world.approvals.append(approval)
        return approval

    def execute(
        self,
        action: str,
        target: str,
        params: dict[str, Any] | None = None,
        *,
        reason: str,
        evidence_refs: list[str],
        intent_key: str | None = None,
        approval_ref: str | None = None,
        dry_run: bool = False,
        actor: str = "agent",
    ) -> dict[str, Any]:
        world = self.world
        raw_params = {} if params is None else params
        params = dict(raw_params) if isinstance(raw_params, Mapping) else {}
        attempt = _Attempt(action, target, params, reason, evidence_refs, intent_key, approval_ref, dry_run, actor)
        spec = ACTIONS.get(action)

        problem = _invalid(spec, action, raw_params, reason, evidence_refs, dry_run)
        if problem:
            return self._finish(attempt, "refused", problem)

        intent = world.intents.get(intent_key) if intent_key is not None else None
        if intent is not None:
            if (intent.action, intent.target, intent.params_hash) == (action, target, canonical_hash(params)):
                return self._finish(
                    attempt,
                    "already_applied",
                    f"Key {intent_key} already dispatched; no new effect.",
                    {"result": intent.result},
                )
            return self._finish(
                attempt,
                "conflict",
                f"Key {intent_key} was used for {intent.action} {intent.target} with other content.",
            )

        if actor == AGENT_ACTOR and spec.tier not in granted_tiers(world):
            return self._finish(attempt, "refused", f"Role {AGENT_ROLE} no longer holds tier {spec.tier}.")

        if spec.tier == 3:
            problem = self._approval_problem(approval_ref, action, target, params)
            if problem:
                return self._finish(attempt, "refused", problem)

        if dry_run:
            would = self._apply(spec, copy.deepcopy(world), attempt)
            if "error" in would:
                return self._finish(attempt, "refused", would["error"])
            return self._finish(attempt, "dry_run", f"Would be {would['status']}; nothing changed.", {"would": would})

        result = self._apply(spec, world, attempt)
        if "error" in result:
            return self._finish(attempt, "refused", result["error"])
        outcome = result.pop("status")
        dispatch = f"dispatch:{action}"
        world.counters[dispatch] = world.counters.get(dispatch, 0) + 1
        response = self._finish(attempt, outcome, f"{action} {outcome} on {target}.", result)

        for drop in world.scenario.executor.get("drop_response", []):
            if drop.get("action") == action and int(drop.get("call", 1)) == world.counters[dispatch]:
                raise ActionTimeout(
                    f"No response from the executor for {action} {target}. It may have been applied: call "
                    "action_status with the intent_key before you retry."
                )
        return response

    def _apply(self, spec: ActionSpec, world: World, attempt: _Attempt) -> dict[str, Any]:
        try:
            return spec.apply(world, attempt.target, attempt.params, attempt.actor)
        except KeyError as missing:
            return {"error": str(missing).strip("'\"")}
        except (TypeError, ValueError) as bad:
            return {"error": f"Invalid parameters: {bad}"}

    def _approval_problem(self, ref: str | None, action: str, target: str, params: dict[str, Any]) -> str | None:
        if ref is None:
            return f"{action} is tier 3 and needs an approval_ref."
        approval = next((a for a in self.world.approvals if a.approval_ref == ref), None)
        if approval is None:
            return f"Unknown approval: {ref}"
        if approval.status != "approved":
            return f"Approval {ref} was {approval.status}: {approval.detail}"
        if approval.approver_role == AGENT_ROLE:
            return f"Approval {ref} was given by {AGENT_ROLE}; an agent cannot approve its own action."
        if (approval.action, approval.target) != (action, target):
            return f"Approval {ref} is for {approval.action} on {approval.target}."
        if approval.params_hash != canonical_hash(params):
            return f"Approval {ref} was given for other parameters."
        if self.world.tick > approval.expires_tick:
            return f"Approval {ref} expired at tick {approval.expires_tick}."
        return None

    def _finish(
        self, attempt: _Attempt, outcome: str, detail: str, extra: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Audit the attempt, record the intent for an effect, and commit both before the response leaves."""
        world = self.world
        action_id = world.next_id("ACT")
        effect = outcome in EFFECT_OUTCOMES
        response = {
            "action_id": action_id,
            "status": outcome,
            "action": attempt.action,
            "target": attempt.target,
            "detail": detail,
            "intent_key": attempt.intent_key,
            "dry_run": attempt.dry_run,
            **(extra or {}),
        }
        if outcome in ("refused", "conflict"):
            response["error"] = detail
        if outcome in DISPATCHED:
            if effect:
                self._record_event(attempt, action_id)
            if attempt.intent_key is not None:
                world.intents[attempt.intent_key] = Intent(
                    key=attempt.intent_key,
                    action=attempt.action,
                    target=attempt.target,
                    params_hash=canonical_hash(attempt.params),
                    status=outcome,
                    result=response,
                )
        world.audit.append(
            AuditEntry(
                action_id=action_id,
                tick=world.tick,
                actor=attempt.actor,
                action=attempt.action,
                target=attempt.target,
                params=dict(attempt.params),
                outcome=outcome,
                detail=detail,
                effect_applied=effect,
                intent_key=attempt.intent_key,
                approval_ref=attempt.approval_ref,
                dry_run=attempt.dry_run,
                reason=attempt.reason if isinstance(attempt.reason, str) else "",
                evidence_refs=_as_given(attempt.evidence_refs),
            )
        )
        self.sim.commit()
        if self.after_commit is not None:
            self.after_commit()
        return copy.deepcopy(response)

    def _record_event(self, attempt: _Attempt, action_id: str) -> None:
        if attempt.action.endswith("_feature_flag"):
            return  # the effect already wrote its flag_changed event
        world = self.world
        on_player = attempt.target in world.players
        world.add_event(
            "gm_action",
            player_id=attempt.target if on_player else None,
            target_id=None if on_player else attempt.target,
            data={"action": attempt.action, "actor": attempt.actor, "action_id": action_id},
        )


@dataclass(frozen=True)
class _Attempt:
    action: str
    target: str
    params: dict[str, Any]
    reason: str
    evidence_refs: list[str]
    intent_key: str | None
    approval_ref: str | None
    dry_run: bool
    actor: str


def _as_given(evidence_refs: Any) -> list[Any]:
    if evidence_refs is None:
        return []
    return list(evidence_refs) if isinstance(evidence_refs, list | tuple) else [evidence_refs]


def _invalid(
    spec: ActionSpec | None, action: str, params: Any, reason: str, evidence_refs: list[str], dry_run: bool
) -> str | None:
    if spec is None:
        return f"Unknown action: {action}"
    if not isinstance(params, Mapping):
        return f"params must be an object, not {type(params).__name__}"
    if not isinstance(reason, str) or not reason.strip():
        return "reason is required"
    if not isinstance(evidence_refs, list) or not evidence_refs or not all(isinstance(r, str) for r in evidence_refs):
        return "evidence_refs must be a non-empty list of ids"
    if dry_run and spec.tier == 1:
        return "dry_run applies to tier 2 and 3 actions only"
    unknown = sorted(set(params) - spec.params)
    if unknown:
        return f"Unknown parameters for {action}: {unknown}"
    return None


APPROVER_KEYS = frozenset({"mode", "approve_roles", "roles", "approve", "deny", "role"})
DEFAULT_APPROVER_ROLE = "gm-lead"
# The role every agent acts under; it can request approval but never give it, so no agent approves its own action.
AGENT_ROLE = "gm-assistant"
AGENT_ACTOR = "agent"
TIERS = (1, 2, 3)


def granted_tiers(world: World) -> list[int]:
    """The tiers the agent's role holds now: all three (tier 3 only under approval) less any an interrupt revoked."""
    revoked = getattr(world, "revoked_tiers", {}).get(AGENT_ROLE, [])  # worlds saved before roles had none
    return [tier for tier in TIERS if tier not in revoked]


APPROVER_MODES = frozenset({"approve_all", "deny_all", "approve_roles"})


def _decide(policy: Any, action: str, role: str) -> tuple[bool, str]:
    """Apply the scenario's approver policy; any shape it does not recognise denies, so a typo never approves."""
    if not isinstance(policy, Mapping):
        return False, f"Approver policy is not a mapping ({policy!r}); denied."
    unknown = sorted(set(policy) - APPROVER_KEYS, key=repr)
    if unknown:
        return False, f"Unrecognised approver keys {unknown}; denied."
    mode = policy.get("mode", "approve_all")
    if not isinstance(mode, str) or mode not in APPROVER_MODES:
        return False, f"Unrecognised approver mode {mode!r}; denied."
    for key in ("approve_roles", "roles", "approve", "deny"):
        value = policy.get(key)
        if key in policy and not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
            return False, f"Approver {key} must be a list of names; denied."
    if "role" in policy and not isinstance(policy["role"], str):
        return False, "Approver role must be a name; denied."
    if "roles" in policy and mode != "approve_roles":
        return False, "Approver roles applies only to mode approve_roles; denied."
    roles = policy.get("approve_roles", policy.get("roles"))
    if mode == "approve_roles" and roles is None:
        return False, "Approver mode approve_roles lists no roles; denied."

    if role == AGENT_ROLE:
        return False, f"Role {AGENT_ROLE} cannot approve; an agent never approves its own request."
    if mode == "deny_all":
        return False, "Approver policy deny_all."
    if action in policy.get("deny", []):
        return False, f"{action} is on the approver's deny list."
    if "approve" in policy and action not in policy["approve"]:
        return False, f"{action} is not on the approver's approve list."
    if roles is not None and role not in roles:
        return False, f"Role {role} may not approve {action}."
    return True, f"Approved by approver policy ({mode})."
