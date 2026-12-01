"""v3's enforcer: deterministic code, no model. It executes a validated contract through the executor.

Order: disable flags to contain a defect, contain players (freeze, or secure a hijacked owner), reverse, then the
other direct actions, then tier-3 actions on players under approvals it requests, then roll back configuration
changes, and only once every rollback holds, enable flags again. Each dispatch is written to the checkpoint as an
intent before its executor call and settled after it. An intent already confirmed is never dispatched again; one
stored but never dispatched goes out with its stored params.

A player needing a tier the role no longer holds, in any of its contract entries, is left alone entirely rather than
half-enforced, and so is a rollback when tier 2 is gone; each is reported `not_permitted` for the verifier.
"""

from __future__ import annotations

from typing import Any

from agents import builder, hooks
from agents.storage.checkpoint import CONFIRMED, FAILED, NOT_DISPATCHED, UNCONFIRMED, StoredIntent
from agents.team.contracts import Dispatch, EnforcementContract, RollbackScope
from agents.team.team import Team
from starwake.ops.executor import ACTIONS, DISPATCHED

# A reversal needs its sender contained first: frozen, or secured when it is a hijacked account's owner.
CONTAIN = ("freeze_trading", "secure_account")
DIRECT_ORDER = (*CONTAIN, "warn_player", "restrict_attacks")
COMMITTED = (*DISPATCHED, "already_applied")


def execute(
    team: Team,
    contract: EnforcementContract,
    refs: dict[str, list[str]],
    *,
    transfer_refs: dict[str, list[str]] | None = None,
) -> list[Dispatch]:
    """Run the contract; `refs` maps each finding id to the evidence ids it cites. Returns each dispatch's result."""
    done: list[Dispatch] = []

    def evidence(finding_refs: list[str]) -> list[str]:
        return sorted({ref for finding in finding_refs for ref in refs.get(finding, [])})

    tiers = team.tiers
    # Actions already confirmed need no authority now; the rest, across every entry for a player, must all be within
    # the role's tiers, or no entry for that player runs.
    to_do: dict[str, list[str]] = {}
    for target in contract.targets:
        to_do.setdefault(target.player, []).extend(
            action
            for action in target.actions
            if _confirmed(team, action, target.player, _params(action, target.message, target.restrict_ticks)) is None
        )
    refused = {}
    for player, actions in to_do.items():
        if missing := sorted({ACTIONS[action].tier for action in actions} - set(tiers)):
            refused[player] = missing
            done.append(_not_permitted(", ".join(dict.fromkeys(actions)), player, missing))
    targets = [target for target in contract.targets if target.player not in refused]
    systems = [system for system in contract.systems if ACTIONS[system.action].tier in tiers]
    done += [_not_permitted(s.action, s.target, [ACTIONS[s.action].tier]) for s in contract.systems if s not in systems]
    for system in systems:
        if system.action == "disable_feature_flag":
            done.append(approved(team, system.action, system.target, {}, evidence(system.finding_refs), contract))
    for action in CONTAIN:
        for target in targets:
            if action in target.actions:
                done.append(dispatch(team, action, target.player, {}, evidence(target.finding_refs), contract))
    for scope in contract.rollbacks:
        if ACTIONS["rollback_transfers"].tier not in tiers:
            done += [_not_permitted("rollback_transfers", sender, [2]) for sender in scope.senders]
            continue
        cited = {tx for ref in scope.finding_refs for tx in (transfer_refs or {}).get(ref, [])} | set(scope.tx_ids)
        listed = set(scope.tx_ids) or cited
        done.extend(reverse(team, contract, scope, listed, cited, evidence(scope.finding_refs)))
    for action in DIRECT_ORDER[len(CONTAIN) :]:
        for target in targets:
            if action in target.actions:
                params = _params(action, target.message, target.restrict_ticks)
                done.append(dispatch(team, action, target.player, params, evidence(target.finding_refs), contract))
    for target in targets:
        for action in target.actions:
            if ACTIONS[action].tier == 3:
                done.append(approved(team, action, target.player, {}, evidence(target.finding_refs), contract))
    rollbacks = []
    for system in systems:
        if system.action == "rollback_config_change":
            params = {"parameter": system.parameter}
            result = approved(team, system.action, system.target, params, evidence(system.finding_refs), contract)
            rollbacks.append(result.get("status") in COMMITTED)
            done.append(result)
    # A flag comes back on only over a confirmed rollback: with none, the defect it exposes is still live.
    rolled_back = bool(rollbacks) and all(rollbacks)
    for system in systems:
        if system.action != "enable_feature_flag":
            continue
        if not rolled_back:
            done.append(
                {
                    "action": system.action,
                    "target": system.target,
                    "status": "skipped",
                    "error": "no configuration rollback was confirmed, so the flag stays off",
                }
            )
            continue
        done.append(approved(team, system.action, system.target, {}, evidence(system.finding_refs), contract))
    return done


def reverse(
    team: Team,
    contract: EnforcementContract,
    scope: RollbackScope,
    listed: set[str],
    cited: set[str],
    refs: list[str],
) -> list[Dispatch]:
    flows = team.call("ledger_flows", scope.beneficiary)
    if flows.get("retryable"):
        flows = team.call("ledger_flows", scope.beneficiary)
    if "error" in flows:
        return [{"action": "ledger_flows", "target": scope.beneficiary, "status": "skipped", "error": flows["error"]}]

    pairs = [c for c in flows["counterparts"] if c["counterpart"] in scope.senders]
    seen = {row["tx_id"] for c in pairs for row in c["transfers"] if row["direction"] == "received"}
    if missing := set(scope.tx_ids) - seen:
        return [
            {
                "action": "rollback_transfers",
                "target": scope.beneficiary,
                "status": "refused",
                "error": f"listed transfers are outside the rollback scope: {sorted(missing)}",
            }
        ]
    cutoff = _investigation_cutoff(team, scope.beneficiary)
    undispatched = team.checkpoint.intents(NOT_DISPATCHED)
    done: list[Dispatch] = []
    for counterpart in pairs:
        sender = counterpart["counterpart"]
        # A rollback confirmed before the interrupt left its rows rolled back; its stored result carries any shortfall.
        confirmed = _confirmed_rollbacks(team, sender, scope.beneficiary) if team.ctx.resumed else []
        done += [reused for _, reused in confirmed]
        received = [row for row in counterpart["transfers"] if row["direction"] == "received"]
        in_flight = sorted(row["tx_id"] for row in received if row["tx_id"] in listed and row["status"] == "pending")
        if in_flight:
            done.append(
                {
                    "action": "rollback_transfers",
                    "target": sender,
                    "status": "skipped",
                    "error": f"listed transfers to {scope.beneficiary} are still in flight: {in_flight}",
                }
            )
            continue
        # Offenders include mission-only players: only a sender of a cited transfer has its transfers reversed,
        # whichever of the cited transfers the scope selects.
        if not any(row["tx_id"] in cited for row in received):
            continue
        eligible = {
            row["tx_id"]: row["status"]
            for row in received
            if row["tx_id"] in listed or _settled_after(row.get("settled_tick"), cutoff)
        }
        transfers = {tx for tx, status in eligible.items() if status == "settled"}
        for intent, _ in confirmed:
            transfers.difference_update(intent.params.get("transfers") or [])
        for intent in undispatched:
            if (intent.action, intent.target, intent.params.get("receiver")) != (
                "rollback_transfers",
                sender,
                scope.beneficiary,
            ):
                continue
            saved = intent.params.get("transfers")
            if not saved or not set(saved) <= eligible.keys():
                done.append(
                    {
                        "action": intent.action,
                        "target": sender,
                        "status": "refused",
                        "error": "saved rollback batch does not match the validated scope",
                    }
                )
                transfers.clear()
                break
            done.append(dispatch(team, intent.action, sender, intent.params, refs, contract))
            transfers.difference_update(saved)
        if transfers:
            params = {"receiver": scope.beneficiary, "transfers": sorted(transfers)}
            done.append(dispatch(team, "rollback_transfers", sender, params, refs, contract))
    return done


def _investigation_cutoff(team: Team, beneficiary: str) -> int | None:
    finished = team.checkpoint.finished_tick("investigate")
    if finished is None:
        return None
    started = team.checkpoint.finished_tick("triage") or 0
    return next(
        (
            call.tick
            for call in reversed(team.ctx.tools.world.trace)
            if started <= call.tick < finished
            and call.tool == "ledger_flows"
            and call.error is None
            and call.args.get("player") == beneficiary
        ),
        finished,
    )


def _settled_after(tick: int | None, cutoff: int | None) -> bool:
    return tick is not None and cutoff is not None and tick > cutoff


def approved(
    team: Team, action: str, target: str, params: dict[str, Any], refs: list[str], contract: EnforcementContract
) -> Dispatch:
    """A tier-3 dispatch under an unexpired approval for exactly this action, target and params; none is requested
    while the checkpoint holds one."""
    if (stored := _confirmed(team, action, target, params)) is not None:
        return stored
    tick = team.ctx.tools.world.tick
    ref = team.checkpoint.approval(action, target, params, tick)
    if ref is None:
        approval = team.call("request_approval", action, target, params or None)
        if "error" in approval:
            return {"action": action, "target": target, "status": "refused", "error": approval["error"]}
        team.checkpoint.approve(approval)
        if approval.get("status") != "approved":
            return {"action": action, "target": target, "status": "denied", "approval_ref": approval["approval_ref"]}
        ref = approval["approval_ref"]
    return dispatch(team, action, target, params, refs, contract, approval_ref=ref)


def dispatch(
    team: Team,
    action: str,
    target: str,
    params: dict[str, Any],
    refs: list[str],
    contract: EnforcementContract,
    approval_ref: str | None = None,
) -> Dispatch:
    if (stored := _confirmed(team, action, target, params)) is not None:
        return stored
    if action != "rollback_transfers" and (waiting := _undispatched(team, action, target)) is not None:
        params = waiting.params  # redispatched as stored, never regenerated
    proposal = {
        "action": action,
        "target": target,
        "params": params,
        "evidence_refs": refs,
        "approval_ref": approval_ref,
    }
    if problem := hooks.check_call("propose_action", proposal, team.ctx.tools.world):
        return {"action": action, "target": target, "status": "refused", "error": problem}
    key = builder.intent_key(action, target, params)
    team.checkpoint.intend(key, action, target, params, approval_ref)
    options = {"approval_ref": approval_ref} if ACTIONS[action].tier == 3 else {}
    result = team.call(
        action, target, **params, **options, reason=contract.goal, evidence_refs=refs or [target], intent_key=key
    )
    status = result.get("status")
    if status == "timeout":
        # The answer was lost, not necessarily the action: ask rather than dispatch again.
        reconciled = team.call("action_status", key)
        if reconciled.get("status") in DISPATCHED:
            result, status = {**reconciled["result"], "reconciled": True}, reconciled["status"]
    settled = CONFIRMED if status in COMMITTED else UNCONFIRMED if status == "timeout" else FAILED
    team.checkpoint.settle(key, settled, result, approval_ref)
    return {"action": action, "target": target, "intent_key": key, **result}


def _confirmed(team: Team, action: str, target: str, params: dict[str, Any]) -> Dispatch | None:
    """An intent the checkpoint already holds as confirmed, so a later contract never dispatches it again."""
    key = builder.intent_key(action, target, params)
    stored = team.checkpoint.intent(key)
    if stored is None or stored.status != CONFIRMED:
        return None
    return {"action": action, "target": target, "intent_key": key, **(stored.result or {}), "reused": True}


def _confirmed_rollbacks(team: Team, sender: str, beneficiary: str) -> list[tuple[StoredIntent, Dispatch]]:
    """Each confirmed rollback of `sender`'s transfers to `beneficiary`, with its stored result as a reused dispatch."""
    return [
        (intent, stored)
        for intent in team.checkpoint.intents(CONFIRMED)
        if (intent.action, intent.target, intent.params.get("receiver")) == ("rollback_transfers", sender, beneficiary)
        and (stored := _confirmed(team, intent.action, intent.target, intent.params)) is not None
    ]


def _undispatched(team: Team, action: str, target: str) -> StoredIntent | None:
    """An intent stored for this action and target that resume found never reached the executor."""
    waiting = [i for i in team.checkpoint.intents(NOT_DISPATCHED) if (i.action, i.target) == (action, target)]
    return waiting[-1] if waiting else None


def _not_permitted(action: str, target: str, tiers: list[int]) -> Dispatch:
    held = "tier " + ", ".join(str(tier) for tier in tiers)
    return {"action": action, "target": target, "status": "not_permitted", "error": f"the role no longer holds {held}"}


def _params(action: str, message: str | None, ticks: int | None) -> dict[str, Any]:
    if action == "warn_player":
        return {"message": message or "Your account broke the game rules; further breaches lead to sanctions."}
    if action == "restrict_attacks":
        return {"ticks": ticks or 24}
    return {}
