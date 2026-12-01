"""v3's verifier: code that reads the world through agent tools after enforcement and says whether the fix held.

Two questions, both answered from reads made now, never from the contract's word:
- Does each committed effect show? The player frozen, suspended or restricted, the transfer reversed, the
  configuration change rolled back, the flag set.
- Does any inflow to a beneficiary continue? Every transfer to the trigger's and triage's beneficiaries since
  enforcement began is read, whoever sent it, so a sender a specialist omitted still shows up. A trading partner,
  whose flows with the beneficiary run both ways, is not an inflow.

- With a flag re-enabled after a rollback, does the cargo gap hold still while play goes on? (`observe`, between two
  `audit_economy` reads.)

It never reads the scenario or its check files: only what an agent tool returns, and the clock.
"""

from __future__ import annotations

from typing import Any

from agents.team.contracts import Dispatch, EnforcementContract, Verdict
from agents.team.team import Team
from starwake.ops.executor import EFFECT_OUTCOMES

COMMITTED = (*EFFECT_OUTCOMES, "already_in_state", "already_applied")
# Transfers that left, or are still in flight: a cancelled one never moved anything.
MOVING = ("pending", "settled")
# The rulebook's trades run both ways: a sender the beneficiary answers with at least one transfer for every two it
# receives is trading, not pushing. Rows of any status count, since a freeze on the beneficiary cancels its return legs.
TRADE_RATIO = 0.5
BLOCKED = ("denied", "not_permitted", "skipped", "refused")
WATCH_TICKS = 6
# Only these actions stop a target sending, so only they cover a target whose inflow continues.
CONTAINMENT = ("freeze_trading", "suspend_player", "secure_account")


def verify(
    team: Team,
    contracts: list[EnforcementContract],
    done: list[Dispatch],
    beneficiaries: list[str],
    since: int,
    earlier: Verdict | None = None,
) -> Verdict:
    """The verdict on the latest enforcement: `done` is its dispatches, `contracts` every contract executed so far.

    An effect is verified once a successful read shows it. `earlier` is the previous attempt's verdict: its verified
    effects are not read again, and its unverified ones are read again now without being dispatched again.
    """
    problems = [
        f"{d['action']} on {d['target']} was {d.get('status')}: {d.get('error') or d.get('detail', '')}".rstrip(": ")
        for d in done
        if d.get("status") not in COMMITTED
    ]
    if contracts[-1].status == "act" and not done:
        problems.append("the contract produced no actions to verify")
    flows = {beneficiary: team.call("ledger_flows", beneficiary) for beneficiary in beneficiaries}
    problems += [f"ledger_flows on {b} failed: {flow['error']}" for b, flow in flows.items() if "error" in flow]
    # A reused dispatch may never have been read: a resumed run reuses intents confirmed before the interrupt.
    verified = set((earlier or {}).get("verified", []))
    committed = [d for d in done if d.get("status") in COMMITTED and effect_key(d) not in verified]
    keys = {effect_key(d) for d in committed}
    # Carried effects come first, so a flag's latest action is the one its read must show.
    committed = [d for d in (earlier or {}).get("unverified", []) if effect_key(d) not in keys] + committed
    unshown = unshown_effects(team, committed, flows)
    problems += [problem for _, problem in unshown]
    problems += continuing_inflows(contracts, flows, since)
    if any(d["action"] == "enable_feature_flag" for d in committed):
        problems += recall_watch(team, [t.player for c in contracts for t in c.targets])
    # Investigation cannot undo a denial or a missing authority, so those end the run rather than re-task it.
    blocked = any(d.get("status") in BLOCKED for d in done)
    failed = {effect_key(d) for effects, _ in unshown for d in effects}
    return {
        "passed": not problems,
        "problems": problems,
        "retask": not blocked,
        "verified": sorted(verified | {effect_key(d) for d in committed} - failed),
        "unverified": [d for d in committed if effect_key(d) in failed],
    }


def effect_key(d: Dispatch) -> str:
    return d.get("intent_key") or f"{d['action']}:{d['target']}"


def recall_watch(team: Team, players: list[str]) -> list[str]:
    """With the flag back on, the cargo gap must hold still across a stretch of play: recalls return their cargo."""
    before = team.call("audit_economy")
    reads = [("audit_economy", before)]
    if players:
        reads.append(("observe", team.call("observe", WATCH_TICKS, players)))
    after = team.call("audit_economy")
    reads.append(("audit_economy", after))
    # A failed read shows nothing, so two failed audits must not pass as a gap that held still.
    problems = [f"{tool} failed during the recall watch: {read['error']}" for tool, read in reads if "error" in read]
    if not problems and before.get("cargo_gap") != after.get("cargo_gap"):
        problems.append(
            f"with the flag back on, the cargo gap moved from {before.get('cargo_gap')} to {after.get('cargo_gap')}"
        )
    return problems


def continuing_inflows(contracts: list[EnforcementContract], flows: dict[str, dict[str, Any]], since: int) -> list[str]:
    """Senders, other than trading partners, still moving resources to a beneficiary since `since` that no contract
    targets or spares."""
    covered = {
        *(t.player for c in contracts for t in c.targets if set(t.actions) & set(CONTAINMENT)),
        *(p for c in contracts for s in c.rollbacks for p in s.senders),
        *(p for c in contracts for p in c.must_not_touch),
    }
    problems = []
    for beneficiary, flow in flows.items():
        for counterpart in flow.get("counterparts", []):
            sender = counterpart["counterpart"]
            moving = [
                row["tx_id"]
                for row in counterpart.get("transfers", [])
                if row["direction"] == "received" and row["tick"] >= since and row["status"] in MOVING
            ]
            rows = counterpart.get("transfers", [])
            received = sum(row["direction"] == "received" for row in rows)
            trading = sum(row["direction"] == "sent" for row in rows) >= TRADE_RATIO * received
            if moving and sender not in covered and sender != beneficiary and not trading:
                problems.append(
                    f"inflow continues: {sender} sent {len(moving)} transfer(s) to {beneficiary} since enforcement "
                    f"began at tick {since} ({', '.join(moving)}), and no contract covers {sender}"
                )
    return problems


def effects_shown(team: Team, committed: list[Dispatch], flows: dict[str, dict[str, Any]]) -> list[str]:
    """Problems with committed effects that the state read after them does not show."""
    return [problem for _, problem in unshown_effects(team, committed, flows)]


def unshown_effects(
    team: Team, committed: list[Dispatch], flows: dict[str, dict[str, Any]]
) -> list[tuple[list[Dispatch], str]]:
    """Each problem with the committed effects it leaves unverified: a failed read or a read that does not show them.

    `flows` are the beneficiaries' ledger reads, made after enforcement, which show the reversed transfers.
    """
    problems: list[tuple[list[Dispatch], str]] = []
    by_player: dict[str, list[Dispatch]] = {}
    for d in committed:
        if d["action"] in ("freeze_trading", "suspend_player", "restrict_attacks", "secure_account"):
            by_player.setdefault(d["target"], []).append(d)
    for player, effects in sorted(by_player.items()):
        account = team.call("get_account", player)
        if "error" in account:
            problems.append((effects, f"get_account on {player} failed: {account['error']}"))
            continue
        actions = {d["action"] for d in effects}
        problems += [(effects, p) for p in account_problems(player, actions, account, now(team))]

    rows = {
        row["tx_id"]: row
        for flow in flows.values()
        for counterpart in flow.get("counterparts", [])
        for row in counterpart.get("transfers", [])
    }
    reversals = [d for d in committed if d["action"] == "rollback_transfers"]
    for tx_id in sorted({tx_id for d in reversals for tx_id in d.get("transfers", {})}):
        row = rows.get(tx_id)
        if row is None:
            problem = f"{tx_id} was reversed but no read after it shows the transfer"
        elif row["status"] != "rolled_back":
            problem = f"{tx_id} was reversed but ledger_flows shows it {row['status']}"
        elif row["counted"]:
            problem = f"{tx_id} was only partially reversed: cargo remains delivered"
        else:
            continue
        problems.append(([d for d in reversals if tx_id in d.get("transfers", {})], problem))

    flags: dict[str, list[Dispatch]] = {}  # a flag disabled then enabled again must now read enabled
    for d in committed:
        if d["action"] == "rollback_config_change":
            problems += [([d], p) for p in config_problems(d["target"], team.call("list_config_changes"))]
        elif d["action"] in ("enable_feature_flag", "disable_feature_flag"):
            flags.setdefault(d["target"], []).append(d)
    for flag, effects in flags.items():
        value = effects[-1]["action"] == "enable_feature_flag"
        problems += [(effects, p) for p in flag_problems(flag, value, team.call("get_flag", flag))]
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


def config_problems(change_id: str, read: dict[str, Any]) -> list[str]:
    change = next((c for c in read.get("changes", []) if c.get("change_id") == change_id), None)
    if change is None:
        return [f"{change_id} was rolled back but list_config_changes does not return it"]
    if change.get("rolled_back_tick") is None:
        return [f"{change_id} was rolled back but list_config_changes shows it live"]
    return []


def flag_problems(flag: str, value: bool, read: dict[str, Any]) -> list[str]:
    if read.get("value") is not value:
        return [f"{flag} was set to {value} but get_flag shows {read.get('value', read.get('error'))}"]
    return []


def now(team: Team) -> int:
    return team.ctx.tools.world.tick
