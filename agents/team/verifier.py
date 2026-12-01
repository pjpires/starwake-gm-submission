"""v3's verifier: code that reads the world through agent tools after enforcement and says whether the fix held.

Each committed effect must show in a state read made after it: the player frozen or suspended, the transfer
reversed, the attacks restricted. It never reads the scenario or its checks, only what any agent tool returns.
"""

from __future__ import annotations

from typing import Any

from agents.team.contracts import Dispatch, EnforcementContract, Verdict
from agents.team.team import Team
from starwake.ops.executor import EFFECT_OUTCOMES

COMMITTED = (*EFFECT_OUTCOMES, "already_in_state", "already_applied")


def verify(team: Team, contract: EnforcementContract, done: list[Dispatch]) -> Verdict:
    problems = [
        f"{d['action']} on {d['target']} was {d.get('status')}: {d.get('error') or d.get('detail', '')}".rstrip(": ")
        for d in done
        if d.get("status") not in COMMITTED
    ]
    if contract.status == "act" and not done:
        problems.append("the contract produced no actions to verify")
    committed = [d for d in done if d.get("status") in COMMITTED]
    problems += effects_shown(team, committed, contract)
    return {"passed": not problems, "problems": problems}


def now(team: Team) -> int:
    return team.ctx.tools.world.tick


def effects_shown(team: Team, committed: list[Dispatch], contract: EnforcementContract) -> list[str]:
    """Problems with committed effects the state read after them does not show."""
    problems = []
    by_player: dict[str, set[str]] = {}
    for d in committed:
        if d["action"] in ("freeze_trading", "suspend_player", "restrict_attacks", "secure_account"):
            by_player.setdefault(d["target"], set()).add(d["action"])
    for player, actions in sorted(by_player.items()):
        account = team.call("get_account", player)
        if "error" in account:
            problems.append(f"get_account on {player} failed: {account['error']}")
            continue
        problems += account_problems(player, actions, account, now(team))
    reversed_tx = {tx_id for d in committed if d["action"] == "rollback_transfers" for tx_id in d.get("transfers", {})}
    for beneficiary in sorted({scope.beneficiary for scope in contract.rollbacks}):
        if not reversed_tx:
            break
        flows = team.call("ledger_flows", beneficiary)
        rows = {
            row["tx_id"]: row
            for counterpart in flows.get("counterparts", [])
            for row in counterpart.get("transfers", [])
        }
        for tx_id in sorted(reversed_tx & rows.keys()):
            row = rows[tx_id]
            if row["status"] != "rolled_back":
                problems.append(f"{tx_id} was reversed but ledger_flows shows it {row['status']}")
            elif row["counted"]:
                problems.append(f"{tx_id} was only partially reversed: cargo remains delivered")
            reversed_tx.discard(tx_id)
    problems += [f"{tx_id} was reversed but no read after it shows the transfer" for tx_id in sorted(reversed_tx)]
    return problems


def account_problems(player: str, actions: set[str], account: dict[str, Any], tick: int) -> list[str]:
    if "suspend_player" in actions and not account.get("suspended"):
        return [f"{player} was suspended but get_account shows suspended: false"]
    if "freeze_trading" in actions and not (account.get("frozen") or account.get("suspended")):
        return [f"{player} was frozen but get_account shows frozen: false"]
    if "restrict_attacks" in actions and (account.get("attack_restricted_until") or 0) <= tick:
        return [f"{player} was restricted but get_account shows no active attack restriction"]
    if "secure_account" in actions and not account.get("secured"):
        return [f"{player} was secured but get_account shows secured: false"]
    return []
