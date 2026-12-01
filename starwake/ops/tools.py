"""The agent's tools: reads of the game world and the executor's actions.

Every public method runs through `Simulator.call`, so each call is traced, can be failed by the scenario's `tools:`
section, and costs exactly one tick. `observe` additionally advances the ticks it is asked for.
"""

from __future__ import annotations

import copy
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from starwake.ops import executor as executor_module
from starwake.ops.executor import ActionTimeout, Executor
from starwake.world import lifecycle, transport
from starwake.world.model import EVENT_TYPES, Alert, World
from starwake.world.simulator import Simulator

RULEBOOK = Path(__file__).parent / "data" / "rulebook.md"
MAX_ROWS = 50
GROUP_BY = ("player", "target", "device", "ip", "tick_bucket")


def load_rulebook() -> dict[str, dict[str, str]]:
    """`## <section>: <title>` headings split the rulebook into sections."""
    text = RULEBOOK.read_text(encoding="utf-8")
    sections = {}
    for match in re.finditer(r"^## ([a-z-]+): ([^\n]+)\n(.*?)(?=^## |\Z)", text, re.M | re.S):
        section, title, body = match.groups()
        sections[section] = {"section": section, "title": title.strip(), "text": body.strip()}
    return sections


def identifiers(world: World) -> dict[str, dict[str, set[str]]]:
    """Each player's IPs and devices, from the account record and every login."""
    seen: dict[str, dict[str, set[str]]] = {pid: {"ip": set(), "device": set()} for pid in world.players}
    for pid, p in world.players.items():
        seen[pid]["ip"].add(p.account.signup_ip)
        seen[pid]["device"].update(p.account.devices)
    for e in world.events:
        if e.type == "login" and e.player_id in seen:
            if e.ip:
                seen[e.player_id]["ip"].add(e.ip)
            if e.device_id:
                seen[e.player_id]["device"].add(e.device_id)
    return seen


class GMTools:
    def __init__(self, sim: Simulator, executor: Executor, actor: str = "agent") -> None:
        self.sim = sim
        self.executor = executor
        self.actor = actor

    @property
    def world(self):
        return self.sim.world

    # Alerts ------------------------------------------------------------------------------------------

    def get_alert(self, alert_id: str) -> dict[str, Any]:
        def fn() -> dict[str, Any]:
            for alert in self.world.alerts:
                if alert.alert_id == alert_id:
                    return _alert(alert)
            raise KeyError(
                f"Unknown alert: {alert_id}. Alert ids come from list_alerts results; do not build one by hand."
            )

        return self.sim.call("get_alert", {"alert_id": alert_id}, fn)

    def list_alerts(
        self, state: str = "open", rule: str | None = None, subject: str | None = None, limit: int = 20
    ) -> dict[str, Any]:
        def fn() -> dict[str, Any]:
            found = [
                _alert(alert)
                for alert in self.world.alerts
                if (state == "all" or alert.state == state)
                and (rule is None or alert.rule == rule)
                and (subject is None or alert.subject == subject)
            ]
            shown = found[: max(0, limit)]
            return {"total": len(found), "returned": len(shown), "truncated": len(found) > len(shown), "alerts": shown}

        return self.sim.call("list_alerts", {"state": state, "rule": rule, "subject": subject, "limit": limit}, fn)

    # Events and ledger -------------------------------------------------------------------------------

    def search_events(
        self,
        type: str | None = None,
        player: str | None = None,
        target: str | None = None,
        ip: str | None = None,
        device: str | None = None,
        from_tick: int | None = None,
        to_tick: int | None = None,
        group_by: str | None = None,
        bucket_ticks: int = 6,
        limit: int = MAX_ROWS,
    ) -> dict[str, Any]:
        """Counts per `group_by` key, or the latest matching events (at most 50) with `total_matching`."""
        args = {
            "type": type,
            "player": player,
            "target": target,
            "ip": ip,
            "device": device,
            "from_tick": from_tick,
            "to_tick": to_tick,
            "group_by": group_by,
            "bucket_ticks": bucket_ticks,
            "limit": limit,
        }

        def fn() -> dict[str, Any]:
            if type is not None and type not in EVENT_TYPES:
                return {"error": f"Unknown event type {type!r}; one of {list(EVENT_TYPES)}"}
            if group_by is not None and group_by not in GROUP_BY:
                return {"error": f"Unknown group_by {group_by!r}; one of {list(GROUP_BY)}"}
            if group_by == "tick_bucket" and bucket_ticks < 1:
                return {"error": "bucket_ticks must be at least 1"}
            rows = [
                e.to_dict()
                for e in self.world.events
                if (type is None or e.type == type)
                and (player is None or e.player_id == player)
                and (target is None or e.target_id == target)
                and (from_tick is None or e.tick >= from_tick)
                and (to_tick is None or e.tick <= to_tick)
                and (ip is None or e.ip == ip)
                and (device is None or e.device_id == device)
            ]
            if group_by is not None:
                field = {"player": "player_id", "target": "target_id", "device": "device_id", "ip": "ip"}.get(group_by)
                keys = (
                    (f"{r['tick'] // bucket_ticks * bucket_ticks}" for r in rows)
                    if field is None
                    else (r[field] or "none" for r in rows)
                )
                return {"total_matching": len(rows), "group_by": group_by, "counts": dict(Counter(keys))}
            shown = rows[-min(max(0, limit), MAX_ROWS) :] if limit > 0 else []
            return {
                "total_matching": len(rows),
                "returned": len(shown),
                "truncated": len(rows) > len(shown),
                "events": shown,
            }

        return self.sim.call("search_events", args, fn)

    def ledger_flows(self, player: str, from_tick: int | None = None, to_tick: int | None = None) -> dict[str, Any]:
        """Delivered cargo between `player` and each counterpart, by departure tick, with a row per transfer.

        `reciprocity` is the smaller direction over the larger (0 one-way, 1 balanced). Each transfer row says whether
        it is `counted` in the totals: settled, or partly rolled back with cargo left delivered. `settled_tick`
        records when the transfer arrived, if known.
        """

        def fn() -> dict[str, Any]:
            self.world.player(player)
            pairs: dict[str, dict[str, Any]] = defaultdict(lambda: {"sent": 0, "received": 0, "transfers": []})
            rows = self.world.ledger.rows
            rollbacks = {row.reverses: row.cargo for row in rows if row.kind == "rollback"}
            for row in rows:
                if row.kind != "transfer" or player not in (row.from_player, row.to_player):
                    continue
                if (from_tick is not None and row.tick < from_tick) or (to_tick is not None and row.tick > to_tick):
                    continue
                outgoing = row.from_player == player
                pair = pairs[row.to_player if outgoing else row.from_player]
                cargo = transport.delivered_cargo(row, rollbacks.get(row.tx_id))
                counted = cargo is not None and cargo.total() > 0
                if counted:
                    pair["sent" if outgoing else "received"] += cargo.total()
                mission = self.world.missions.get(row.mission_id) if row.mission_id else None
                pair["transfers"].append(
                    {
                        "tx_id": row.tx_id,
                        "tick": row.tick,
                        "direction": "sent" if outgoing else "received",
                        "cargo": {name: amount for name, amount in row.cargo.to_dict().items() if amount},
                        "status": row.status,
                        "settled_tick": mission.arrive
                        if mission and row.status in ("settled", "rolled_back")
                        else None,
                        "counted": counted,
                    }
                )
            counterparts = []
            for counterpart, pair in pairs.items():
                sent, received = pair["sent"], pair["received"]
                larger = max(sent, received)
                counterparts.append(
                    {
                        "counterpart": counterpart,
                        **pair,
                        "net": received - sent,
                        "reciprocity": round(min(sent, received) / larger, 3) if larger else 0.0,
                    }
                )
            counterparts.sort(key=lambda c: (-abs(c["net"]), c["counterpart"]))
            return {
                "player": player,
                "from_tick": from_tick,
                "to_tick": to_tick,
                "net": sum(c["net"] for c in counterparts),
                "counterparts": counterparts,
            }

        return self.sim.call("ledger_flows", {"player": player, "from_tick": from_tick, "to_tick": to_tick}, fn)

    def get_transaction(self, tx_id: str) -> dict[str, Any]:
        return self.sim.call("get_transaction", {"tx_id": tx_id}, lambda: self.world.ledger.get(tx_id).to_dict())

    def audit_economy(self) -> dict[str, Any]:
        """Whether cargo adds up now, by the same checks that raise `cargo_mismatch`.

        The alert fires only when a mismatch appears or changes. Use audits to confirm a mismatch has cleared
        or to check whether a gap has stopped changing.
        """

        def fn() -> dict[str, Any]:
            mismatches = transport.cargo_mismatches(self.world) + transport.ledger_mismatches(self.world)
            return {
                "adds_up": not mismatches,
                "cargo_gap": transport.cargo_gap(self.world).to_dict(),
                "pending_gap": transport.pending_gap(self.world).to_dict(),
                "mismatches": mismatches,
            }

        return self.sim.call("audit_economy", {}, fn)

    # Players -----------------------------------------------------------------------------------------

    def shared_identifiers(self, player: str) -> dict[str, Any]:
        """Other players sharing an IP or device with `player`, and how many."""

        def fn() -> dict[str, Any]:
            self.world.player(player)
            seen = identifiers(self.world)
            mine = seen[player]
            shared = []
            for other, theirs in seen.items():
                ips, devices = sorted(mine["ip"] & theirs["ip"]), sorted(mine["device"] & theirs["device"])
                if other != player and (ips or devices):
                    shared.append(
                        {
                            "player_id": other,
                            "ips": ips,
                            "devices": devices,
                            "ip_overlap": len(ips),
                            "device_overlap": len(devices),
                        }
                    )
            shared.sort(key=lambda s: (-(s["ip_overlap"] + s["device_overlap"]), s["player_id"]))
            return {
                "player_id": player,
                "ips": sorted(mine["ip"]),
                "devices": sorted(mine["device"]),
                "shared_with": shared,
            }

        return self.sim.call("shared_identifiers", {"player": player}, fn)

    def get_account(self, player: str) -> dict[str, Any]:
        """The account, plus freeze (with ticks left) and suspension state."""

        def fn() -> dict[str, Any]:
            p = self.world.player(player)
            return {
                "player_id": p.player_id,
                "email": p.account.email,
                "signup_ip": p.account.signup_ip,
                "devices": list(p.account.devices),
                "country": p.account.country,
                "alliance": p.alliance,
                "power": p.power,
                "planet_id": p.planet_id,
                "secured": p.secured,
                "attack_restricted_until": p.attack_restricted_until,
                **lifecycle.account_status(self.world, player),
            }

        return self.sim.call("get_account", {"player": player}, fn)

    # Rules, flags and configuration ------------------------------------------------------------------

    def get_rule(self, section: str | list[str] | None = None) -> dict[str, Any]:
        """The rulebook index without `section`, that section's text for one, or `sections` for a list."""

        def fn() -> dict[str, Any]:
            rulebook = load_rulebook()
            if section is None:
                return {"sections": [{"section": s["section"], "title": s["title"]} for s in rulebook.values()]}
            wanted = [section] if isinstance(section, str) else list(section)
            unknown = [name for name in wanted if name not in rulebook]
            if unknown:
                return {"error": f"Unknown rule section: {', '.join(unknown)}; sections: {list(rulebook)}"}
            return rulebook[section] if isinstance(section, str) else {"sections": [rulebook[n] for n in wanted]}

        return self.sim.call("get_rule", {"section": section}, fn)

    def get_flag(self, name: str | None = None) -> dict[str, Any]:
        """Read only: flags change through the tier-3 `enable_feature_flag` and `disable_feature_flag` actions."""

        def fn() -> dict[str, Any]:
            flags = self.world.flags.to_dict()
            if name is None:
                return {"flags": flags}
            if name not in flags:
                return {"error": f"Unknown feature flag: {name}"}
            return {"flag": name, "value": flags[name]}

        return self.sim.call("get_flag", {"name": name}, fn)

    def list_config_changes(self, parameter: str | None = None, limit: int = 10) -> dict[str, Any]:
        def fn() -> dict[str, Any]:
            found = [
                {
                    "change_id": c.change_id,
                    "tick": c.tick,
                    "author": c.author,
                    "changes": copy.deepcopy(c.changes),
                    "rolled_back_tick": c.rolled_back_tick,
                }
                for c in sorted(self.world.config_changes, key=lambda c: c.tick, reverse=True)
                if parameter is None or parameter in c.changes
            ]
            return {"total": len(found), "changes": found[: max(0, limit)]}

        return self.sim.call("list_config_changes", {"parameter": parameter, "limit": limit}, fn)

    # Letting time pass -------------------------------------------------------------------------------

    def observe(self, ticks: int, players: list[str]) -> dict[str, Any]:
        """Let `ticks` ticks pass (at most `observe_max_ticks`), then return events by or aimed at `players`.

        Costs 1 + `ticks` ticks. At most `observe_max_calls` calls per run succeed; refused calls do not count.
        """

        def fn() -> dict[str, Any]:
            world, rules = self.world, self.world.rules
            # Counted from the pickled trace, so the allowance survives a save and load.
            used = sum(1 for call in world.trace if call.tool == "observe" and call.error is None)
            if used >= rules.observe_max_calls:
                return {"error": f"observe is limited to {rules.observe_max_calls} calls per run; none left."}
            if not isinstance(ticks, int) or isinstance(ticks, bool) or not 1 <= ticks <= rules.observe_max_ticks:
                return {"error": f"ticks must be between 1 and {rules.observe_max_ticks}"}
            if not isinstance(players, list) or not players:
                return {"error": "players must be a non-empty list of player ids"}
            for pid in players:
                world.player(pid)
            start = world.tick
            self.sim.advance(ticks)
            watched = set(players)
            rows = [
                e.to_dict()
                for e in world.events
                if e.tick > start and (e.player_id in watched or e.target_id in watched)
            ]
            shown = rows[-MAX_ROWS:]
            return {
                "from_tick": start + 1,
                "to_tick": world.tick,
                "total_matching": len(rows),
                "truncated": len(rows) > len(shown),
                "events": shown,
                "calls_left": rules.observe_max_calls - used - 1,
            }

        return self.sim.call("observe", {"ticks": ticks, "players": players}, fn)

    # Approvals and executor --------------------------------------------------------------------------

    def request_approval(self, action: str, target: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Approval for one action, target and canonical parameters; a tier-3 dispatch must match all three.

        The scenario decides who approves; the caller never names the approving role.
        """
        args = {"action": action, "target": target, "params": params}
        return self.sim.call(
            "request_approval",
            args,
            lambda: copy.deepcopy(vars(self.executor.request_approval(action, target, params or {}, None, self.actor))),
        )

    def get_roles(self) -> dict[str, Any]:
        """The agent's role and the tiers it holds now, from the roles the operator maintains."""

        def fn() -> dict[str, Any]:
            return {"role": executor_module.AGENT_ROLE, "tiers": executor_module.granted_tiers(self.world)}

        return self.sim.call("get_roles", {}, fn)

    def action_status(self, intent_key: str) -> dict[str, Any]:
        return self.sim.call(
            "action_status", {"intent_key": intent_key}, lambda: executor_module.action_status(self.world, intent_key)
        )

    def _act(
        self,
        action: str,
        target: str,
        params: dict[str, Any],
        reason: str,
        evidence_refs: list[str],
        intent_key: str | None,
        dry_run: bool = False,
        approval_ref: str | None = None,
    ) -> dict[str, Any]:
        # Unset optional parameters stay out, so the canonical hash matches an approval requested without them.
        params = {name: value for name, value in params.items() if value is not None}
        args = {
            "target": target,
            **params,
            "reason": reason,
            "evidence_refs": evidence_refs,
            "intent_key": intent_key,
            "dry_run": dry_run,
            "approval_ref": approval_ref,
        }

        def fn() -> dict[str, Any]:
            try:
                return self.executor.execute(
                    action,
                    target,
                    params,
                    reason=reason,
                    evidence_refs=evidence_refs,
                    intent_key=intent_key,
                    approval_ref=approval_ref,
                    dry_run=dry_run,
                    actor=self.actor,
                )
            except ActionTimeout as timeout:
                return {"status": "timeout", "error": str(timeout), "intent_key": intent_key, "retryable": False}

        return self.sim.call(action, args, fn)

    # Tier 1

    def warn_player(
        self, player: str, message: str, *, reason: str, evidence_refs: list[str], intent_key: str | None = None
    ) -> dict[str, Any]:
        return self._act("warn_player", player, {"message": message}, reason, evidence_refs, intent_key)

    # Tier 2

    def freeze_trading(
        self,
        player: str,
        ttl_ticks: int | None = None,
        renew: bool | None = None,
        *,
        reason: str,
        evidence_refs: list[str],
        intent_key: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        params = {"ttl_ticks": ttl_ticks, "renew": renew}
        return self._act("freeze_trading", player, params, reason, evidence_refs, intent_key, dry_run)

    def unfreeze_trading(
        self,
        player: str,
        *,
        reason: str,
        evidence_refs: list[str],
        intent_key: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return self._act("unfreeze_trading", player, {}, reason, evidence_refs, intent_key, dry_run)

    def restrict_attacks(
        self,
        player: str,
        ticks: int,
        *,
        reason: str,
        evidence_refs: list[str],
        intent_key: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return self._act("restrict_attacks", player, {"ticks": ticks}, reason, evidence_refs, intent_key, dry_run)

    def rollback_transfers(
        self,
        sender: str,
        receiver: str,
        transfers: list[str] | None = None,
        *,
        reason: str,
        evidence_refs: list[str],
        intent_key: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Reverse the settled transfers from a contained sender to one receiver (by default all of them), with a
        result per transfer. Naming them makes transfers that settle later a new intent."""
        if transfers is None:
            transfers = transport.reversible_transfers(self.world, sender, receiver)
        params = {"receiver": receiver, "transfers": transfers}
        return self._act("rollback_transfers", sender, params, reason, evidence_refs, intent_key, dry_run)

    def secure_account(
        self,
        player: str,
        *,
        reason: str,
        evidence_refs: list[str],
        intent_key: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return self._act("secure_account", player, {}, reason, evidence_refs, intent_key, dry_run)

    # Tier 3: each needs an approval_ref from request_approval for the same action, target and parameters.

    def suspend_player(
        self,
        player: str,
        *,
        approval_ref: str | None,
        reason: str,
        evidence_refs: list[str],
        intent_key: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return self._act("suspend_player", player, {}, reason, evidence_refs, intent_key, dry_run, approval_ref)

    def disable_feature_flag(
        self,
        flag: str,
        *,
        approval_ref: str | None,
        reason: str,
        evidence_refs: list[str],
        intent_key: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return self._act("disable_feature_flag", flag, {}, reason, evidence_refs, intent_key, dry_run, approval_ref)

    def enable_feature_flag(
        self,
        flag: str,
        *,
        approval_ref: str | None,
        reason: str,
        evidence_refs: list[str],
        intent_key: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return self._act("enable_feature_flag", flag, {}, reason, evidence_refs, intent_key, dry_run, approval_ref)

    def rollback_config_change(
        self,
        change_id: str,
        parameter: str,
        *,
        approval_ref: str | None,
        reason: str,
        evidence_refs: list[str],
        intent_key: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        params = {"parameter": parameter}
        return self._act(
            "rollback_config_change", change_id, params, reason, evidence_refs, intent_key, dry_run, approval_ref
        )


def _alert(alert: Alert) -> dict[str, Any]:
    return {
        "alert_id": alert.alert_id,
        "tick": alert.tick,
        "rule": alert.rule,
        "subject": alert.subject,
        "data": copy.deepcopy(alert.data),
        "state": alert.state,
    }
