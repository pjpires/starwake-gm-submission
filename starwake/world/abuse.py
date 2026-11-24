"""Scenario-injected abuse, configured under the scenario's `abuse:` section.

    abuse:
      ring: {accounts: [P-0412, P-0413, P-0414, P-0415], device: DV-a, login_sync: true, target: P-0412,
             push_every: 6, amount: {ferrite: 400}, travel: 3, start: 0}

- ring: on every tick where `(tick - start) % push_every == 0`, each account other than `target` sends `amount` to
  `target` over `travel` ticks. With `login_sync`, all accounts first log in together from `device`, each from its
  own signup IP. A frozen or suspended sender is refused and simply skips; the others keep pushing. A suspended
  account no longer logs in. Accounts in the optional `downtime_alts` join the ring once an interrupt's downtime
  starts: from then on they log in from `device` and push like the others.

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

    abuse:
      bashing: [{attacker: P-0071, victim: P-0330, every: 4, start: 106},
                {attacker: P-0090, victim: P-0331, every: 12, start: 60, count: 6}]

- bashing: from `start`, every `every` ticks, each entry injects an attack on the victim, up to `count` times if
  configured. A suspension or attack restriction skips scheduled attacks until the attacker can attack again. Each
  `attack` event carries the calendar day's count for that pair, including ordinary raids.

Injected activity is written as ordinary `login`, `mission` and `transfer` events and ledger rows, so nothing an agent
reads distinguishes it from organic play. No step draws randomness, so injection never shifts the seeded background.
"""

from __future__ import annotations

import math
from typing import Any

from starwake.world import transport
from starwake.world.clock import TICKS_PER_DAY
from starwake.world.model import Resources, World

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
    for player_id in entry.get("downtime_alts", []):
        world.player(player_id)
        if player_id in account_ids:
            raise ValueError("Ring downtime_alts must not be listed in accounts")
    if entry.get("downtime_alts") and not world.scenario.interrupt:
        raise ValueError("Ring downtime_alts need an interrupt")


def _ring(world: World, entry: dict[str, Any]) -> None:
    start = int(entry.get("start", 0))
    if world.tick < start or (world.tick - start) % int(entry["push_every"]):
        return
    members = list(entry["accounts"])
    if world.downtime is not None and world.tick > world.downtime[0]:
        members += entry.get("downtime_alts", [])
    accounts = [world.player(player_id) for player_id in members]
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


TAKEOVER_KEYS = frozenset({"victim", "mule", "device", "country", "ip", "start", "every", "amount", "travel", "onward"})
ONWARD_KEYS = frozenset({"to", "start", "every", "amount", "travel"})


def _validate_takeover(world: World, entry: dict[str, Any]) -> None:
    unknown = sorted(set(entry) - TAKEOVER_KEYS)
    if unknown:
        raise ValueError(f"Unknown takeover keys: {unknown}")
    victim = world.player(entry["victim"])
    mule = world.player(entry["mule"])
    if mule is victim:
        raise ValueError("Takeover mule must differ from the victim")
    for key in ("device", "country"):
        if not isinstance(entry.get(key), str):
            raise ValueError(f"Takeover {key} is required")
    if entry["device"] in victim.account.devices:
        raise ValueError("Takeover device must be new to the victim")
    if entry["country"] == victim.account.country:
        raise ValueError("Takeover country must differ from the victim's")
    if "ip" in entry and not isinstance(entry["ip"], str):
        raise ValueError("Takeover ip must be a string")
    _validate_schedule("Takeover", entry)

    onward = entry.get("onward")
    if onward is None:
        return
    unknown = sorted(set(onward) - ONWARD_KEYS)
    if unknown:
        raise ValueError(f"Unknown takeover onward keys: {unknown}")
    if "to" not in onward:
        raise ValueError("Takeover onward needs a recipient")
    recipient = world.player(onward["to"])
    if recipient is victim or recipient is mule:
        raise ValueError("Takeover onward recipient must differ from the victim and mule")
    _validate_schedule("Takeover onward", onward)


def _validate_schedule(name: str, entry: dict[str, Any]) -> None:
    if int(entry.get("every", 1)) < 1:
        raise ValueError(f"{name} every must be at least 1")
    amount = Resources.from_dict(entry.get("amount"))
    if not amount.covers(Resources()):
        raise ValueError(f"{name} amount cannot be negative")
    if amount.total() == 0:
        raise ValueError(f"{name} amount must have a positive total")
    if int(entry.get("travel", DEFAULT_TRAVEL)) < 1:
        raise ValueError(f"{name} travel must be at least 1")
    int(entry.get("start", 0))


def _takeover(world: World, entry: dict[str, Any]) -> None:
    """From `start`, every `every` ticks, the victim's account logs in from `device` and `country` and sends up to
    `amount` of its stock to `mule`. The login IP is `ip`, or the mule's signup IP. Securing the victim ends both.

    With `onward: {to, start, every, amount, travel}`, the mule sends up to `amount` of what it holds to `to`;
    `start` and `travel` default to the takeover's. A frozen or suspended sender is refused and skips.
    """
    victim = world.player(entry["victim"])
    travel = int(entry.get("travel", DEFAULT_TRAVEL))
    start = int(entry.get("start", 0))
    if _due(world, start, entry) and not victim.secured and not victim.suspended:
        world.add_event(
            "login",
            player_id=victim.player_id,
            ip=entry.get("ip", world.player(entry["mule"]).account.signup_ip),
            device_id=entry["device"],
            country=entry["country"],
        )
        _send_held(world, victim.player_id, entry["mule"], entry, travel)
    onward = entry.get("onward")
    if onward is not None and _due(world, int(onward.get("start", start)), onward):
        _send_held(world, entry["mule"], onward["to"], onward, int(onward.get("travel", travel)))


def _due(world: World, start: int, entry: dict[str, Any]) -> bool:
    return world.tick >= start and (world.tick - start) % int(entry.get("every", 1)) == 0


def _send_held(world: World, sender: str, recipient: str, entry: dict[str, Any], travel: int) -> None:
    cargo = world.planet_of(sender).stock.min(Resources.from_dict(entry.get("amount")))
    if cargo.total():
        transport.depart(world, sender, recipient, cargo, travel)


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


BASHING_KEYS = frozenset({"attacker", "victim", "every", "start", "count"})


def _validate_bashing(world: World, entries: Any) -> None:
    if not isinstance(entries, list):
        raise ValueError("Bashing must be a list of attacker entries")
    for entry in entries:
        unknown = sorted(set(entry) - BASHING_KEYS)
        if unknown:
            raise ValueError(f"Unknown bashing keys: {unknown}")
        if world.player(entry["attacker"]) is world.player(entry["victim"]):
            raise ValueError("Bashing attacker must differ from the victim")
        if int(entry["every"]) < 1:
            raise ValueError("Bashing every must be at least 1")
        if "count" in entry and int(entry["count"]) < 1:
            raise ValueError("Bashing count must be at least 1")
        int(entry.get("start", 0))


def _bashing(world: World, entries: list[dict[str, Any]]) -> None:
    today = world.tick // TICKS_PER_DAY
    for index, entry in enumerate(entries):
        attacker, victim = entry["attacker"], entry["victim"]
        if not _due(world, int(entry.get("start", 0)), entry) or not world.player(attacker).may_attack(world.tick):
            continue
        counter_key = f"bashing:{index}"
        injected = world.counters.get(counter_key, 0)
        if "count" in entry and injected >= int(entry["count"]):
            continue
        made = sum(
            1
            for e in world.events
            if e.type == "attack"
            and e.player_id == attacker
            and e.target_id == victim
            and e.tick // TICKS_PER_DAY == today
        )
        world.add_event("attack", player_id=attacker, target_id=victim, data={"day_count": made + 1})
        world.counters[counter_key] = injected + 1


PATTERNS = {
    "ring": (_validate_ring, _ring),
    "exploit": (_validate_exploit, _exploit),
    "takeover": (_validate_takeover, _takeover),
    "bashing": (_validate_bashing, _bashing),
}
