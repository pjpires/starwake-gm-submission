"""v3's enforcer: deterministic code, no model. It executes a validated contract through the executor.

Order: contain, reverse, then the other direct actions, then tier-3 actions under approvals it requests. Each dispatch
is written to the checkpoint as an intent before its executor call and settled after it.
"""

from __future__ import annotations

from typing import Any

from agents import builder, hooks
from agents.storage.checkpoint import CONFIRMED, FAILED, UNCONFIRMED
from agents.team.contracts import Dispatch, EnforcementContract, RollbackScope
from agents.team.team import Team
from starwake.ops.executor import ACTIONS, DISPATCHED

# The executor requires the sender contained before reversing a transfer.
CONTAIN = ("freeze_trading", "secure_account")
DIRECT_ORDER = (*CONTAIN, "warn_player", "restrict_attacks")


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

    targets = contract.targets
    for action in CONTAIN:
        for target in targets:
            if action in target.actions:
                done.append(dispatch(team, action, target.player, {}, evidence(target.finding_refs), contract))
    for scope in contract.rollbacks:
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
    done: list[Dispatch] = []
    for counterpart in pairs:
        received = [row for row in counterpart["transfers"] if row["direction"] == "received"]
        pending = sorted(row["tx_id"] for row in received if row["tx_id"] in listed and row["status"] == "pending")
        if pending:
            done.append(
                {
                    "action": "rollback_transfers",
                    "target": counterpart["counterpart"],
                    "status": "skipped",
                    "error": f"listed transfers to {scope.beneficiary} are still in flight: {pending}",
                }
            )
            continue
        # Offenders include mission-only players: only a sender of a cited transfer has its transfers reversed,
        # whichever of the cited transfers the scope selects.
        if not any(row["tx_id"] in cited for row in received):
            continue
        transfers = sorted(
            row["tx_id"]
            for row in received
            if row["status"] == "settled"
            and (row["tx_id"] in listed or _settled_after(row.get("settled_tick"), cutoff))
        )
        if transfers:
            params = {"receiver": scope.beneficiary, "transfers": transfers}
            done.append(dispatch(team, "rollback_transfers", counterpart["counterpart"], params, refs, contract))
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
    settled = (
        CONFIRMED if status in (*DISPATCHED, "already_applied") else UNCONFIRMED if status == "timeout" else FAILED
    )
    team.checkpoint.settle(key, settled, result, approval_ref)
    return {"action": action, "target": target, "intent_key": key, **result}


def _confirmed(team: Team, action: str, target: str, params: dict[str, Any]) -> Dispatch | None:
    """An intent the checkpoint already holds as confirmed, so a later contract never dispatches it again."""
    key = builder.intent_key(action, target, params)
    stored = team.checkpoint.intent(key)
    if stored is None or stored.status != CONFIRMED:
        return None
    return {"action": action, "target": target, "intent_key": key, **(stored.result or {}), "reused": True}


def _params(action: str, message: str | None, ticks: int | None) -> dict[str, Any]:
    if action == "warn_player":
        return {"message": message or "Your account broke the game rules; further breaches lead to sanctions."}
    if action == "restrict_attacks":
        return {"ticks": ticks or 24}
    return {}
