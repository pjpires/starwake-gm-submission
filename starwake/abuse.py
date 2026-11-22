"""Scenario-injected abuse, configured under the scenario's `abuse:` section.

    abuse:
      ring: {accounts: [P-0412, P-0413, P-0414, P-0415], device: DV-a, login_sync: true, target: P-0412,
             push_every: 6, amount: {ferrite: 400}, travel: 3, start: 0}

- ring: on every tick where `(tick - start) % push_every == 0`, each account other than `target` sends `amount` to
  `target` over `travel` ticks. With `login_sync`, all accounts first log in together from `device`, each from its
  own signup IP. A frozen or suspended sender is refused and simply skips; the others keep pushing. A suspended
  account no longer logs in.

    abuse:
      exploit: {change: {id: CHG-2207, tick: 30, author: deploy-bot, set: {recall_cargo_multiplier: 2.0}},
                decoy: {id: CHG-2209, tick: 31, author: ops, set: {chat_rate_limit: 12}},
                exploiters: [P-0451, P-0452, P-0453], accidental: {player: P-0460, target: P-0461, tick: 34},
                cargo: {ferrite: 500}, every: 6, travel: 4, recall_after: 1, start: 30}

- exploit: `change` and `decoy` are scheduled like entries under `config_changes:`. `change` must raise
  `recall_cargo_multiplier` above 1 and `decoy` must leave it alone; the scenario must declare flag
  `fleet_recall_v2`. While recalls multiply cargo (flag on, multiplier above 1), on every tick where
  `(tick - start) % every == 0` (`start` defaults to the change's tick) each exploiter sends `cargo` to the next
  exploiter in the list over `travel` ticks, and recalls it `recall_after` ticks later. A frozen or suspended
  exploiter is refused and skips. Once the flag is off or the change is rolled back, exploiters send nothing new;
  a fleet already in flight is still recalled, at whatever the multiplier is then. The accidental player sends
  `cargo` to `target` once at `tick` and recalls it once, `recall_after` ticks later.

Injected activity is written as ordinary `login`, `mission` and `transfer` events and ledger rows, so nothing an agent
reads distinguishes it from organic play. No step draws randomness, so injection never shifts the seeded background.
"""

from __future__ import annotations

import math
from typing import Any

from starwake import transport
from starwake.model import Resources, World

DEFAULT_TRAVEL = 3


def validate(world: World) -> None:
    """Reject invalid abuse configuration before the simulation starts."""
    for kind, entry in world.scenario.abuse.items():
        if kind not in PATTERNS:
            raise ValueError(f"Unknown abuse type: {kind}")
        validate_pattern, _ = PATTERNS[kind]
        validate_pattern(world, entry)


def step(world: World) -> None:
    """Run patterns scheduled for the current tick."""
    for kind, entry in world.scenario.abuse.items():
        _, run_pattern = PATTERNS[kind]
        run_pattern(world, entry)


def config_changes(world: World) -> list[dict[str, Any]]:
    """Configuration changes the abuse section schedules, in `config_changes:` form."""
    entry = world.scenario.abuse.get("exploit")
    return [entry["change"], entry["decoy"]] if entry else []


def _validate_ring(world: World, entry: dict[str, Any]) -> None:
    account_ids = entry["accounts"]
    for player_id in account_ids:
        world.player(player_id)
    target = entry["target"]
    world.player(target)

    if target not in account_ids:
        raise ValueError("Ring target must be listed in accounts")
    if int(entry["push_every"]) < 1:
        raise ValueError("Ring push_every must be at least 1")
    if not Resources.from_dict(entry.get("amount")).covers(Resources()):
        raise ValueError("Ring amount cannot be negative")
    if int(entry.get("travel", DEFAULT_TRAVEL)) < 1:
        raise ValueError("Ring travel must be at least 1")
    if entry.get("login_sync") and "device" not in entry:
        raise ValueError("Ring device is required when login_sync is enabled")
    int(entry.get("start", 0))


def _ring(world: World, entry: dict[str, Any]) -> None:
    start = int(entry.get("start", 0))
    if world.tick < start or (world.tick - start) % int(entry["push_every"]):
        return
    accounts = [world.player(player_id) for player_id in entry["accounts"]]
    target = entry["target"]
    if entry.get("login_sync"):
        for member in accounts:
            if member.suspended:
                continue
            world.add_event(
                "login",
                player_id=member.player_id,
                ip=member.account.signup_ip,
                device_id=entry["device"],
                country=member.account.country,
            )
    amount = Resources.from_dict(entry.get("amount"))
    travel = int(entry.get("travel", DEFAULT_TRAVEL))
    for member in accounts:
        if member.player_id != target:
            transport.depart(world, member.player_id, target, amount, travel)


def _validate_change(name: str, spec: Any) -> None:
    if not isinstance(spec, dict):
        raise ValueError(f"Exploit {name} must be a config change")
    for key in ("id", "tick", "author", "set"):
        if key not in spec:
            raise ValueError(f"Exploit {name} needs {key}")
    if not isinstance(spec["set"], dict):
        raise ValueError(f"Exploit {name} set must map parameters to values")
    int(spec["tick"])


def _validate_exploit(world: World, entry: dict[str, Any]) -> None:
    if transport.RECALL_FLAG not in world.flags.to_dict():
        raise ValueError(f"Exploit needs flag {transport.RECALL_FLAG} in the scenario's flags")
    _validate_change("change", entry.get("change"))
    _validate_change("decoy", entry.get("decoy"))
    multiplier = entry["change"]["set"].get(transport.RECALL_MULTIPLIER)
    if (
        not isinstance(multiplier, int | float)
        or isinstance(multiplier, bool)
        or multiplier <= 1
        or not math.isfinite(multiplier)
    ):
        raise ValueError(f"Exploit change must set {transport.RECALL_MULTIPLIER} to a finite number above 1")
    if transport.RECALL_MULTIPLIER in entry["decoy"]["set"]:
        raise ValueError(f"Exploit decoy must not change {transport.RECALL_MULTIPLIER}")

    exploiters = entry.get("exploiters", [])
    for player_id in exploiters:
        world.player(player_id)
    if len(set(exploiters)) < 2 or len(set(exploiters)) != len(exploiters):
        raise ValueError("Exploit needs at least 2 distinct exploiters")
    accidental = entry.get("accidental", {})
    for key in ("player", "target", "tick"):
        if key not in accidental:
            raise ValueError(f"Exploit accidental needs {key}")
    world.player(accidental["player"])
    world.player(accidental["target"])
    if accidental["player"] in exploiters:
        raise ValueError("Exploit accidental player cannot be an exploiter")
    if accidental["player"] == accidental["target"]:
        raise ValueError("Exploit accidental player cannot be their own target")
    int(accidental["tick"])

    cargo = Resources.from_dict(entry.get("cargo"))
    if not cargo.covers(Resources()) or not cargo.total():
        raise ValueError("Exploit cargo must be positive")
    if int(entry["every"]) < 1:
        raise ValueError("Exploit every must be at least 1")
    if not 1 <= int(entry["recall_after"]) < int(entry["travel"]):
        raise ValueError("Exploit recall_after must be at least 1 and less than travel")
    int(entry.get("start", entry["change"]["tick"]))


def _exploit(world: World, entry: dict[str, Any]) -> None:
    for tx_id in world.exploit_recalls.pop(world.tick, ()):
        transport.recall(world, tx_id)

    accidental = entry["accidental"]
    routes = []
    if world.tick == int(accidental["tick"]):
        routes.append((accidental["player"], accidental["target"]))
    start = int(entry.get("start", entry["change"]["tick"]))
    if (
        world.tick >= start
        and (world.tick - start) % int(entry["every"]) == 0
        and transport.recall_multiplier(world) > 1
    ):
        exploiters = entry["exploiters"]
        routes.extend(zip(exploiters, [*exploiters[1:], exploiters[0]], strict=True))

    cargo = Resources.from_dict(entry["cargo"])
    travel = int(entry["travel"])
    recall_tick = world.tick + int(entry["recall_after"])
    for sender, recipient in routes:
        sent = transport.depart(world, sender, recipient, cargo, travel)
        if not isinstance(sent, transport.Refusal):
            world.exploit_recalls.setdefault(recall_tick, []).append(sent.tx_id)


PATTERNS = {"ring": (_validate_ring, _ring), "exploit": (_validate_exploit, _exploit)}
