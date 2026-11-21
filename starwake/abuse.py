"""Scenario-injected abuse, configured under the scenario's `abuse:` section.

    abuse:
      ring: {accounts: [P-0412, P-0413, P-0414, P-0415], device: DV-a, login_sync: true, target: P-0412,
             push_every: 6, amount: {ferrite: 400}, travel: 3, start: 0}

- ring: on every tick where `(tick - start) % push_every == 0`, each account other than `target` sends `amount` to
  `target` over `travel` ticks. With `login_sync`, all accounts first log in together from `device`, each from its
  own signup IP. A frozen or suspended sender is refused and simply skips; the others keep pushing. A suspended
  account no longer logs in.

Injected activity is written as ordinary `login`, `mission` and `transfer` events and ledger rows, so nothing an agent
reads distinguishes it from organic play. No step draws randomness, so injection never shifts the seeded background.
"""

from __future__ import annotations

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


PATTERNS = {"ring": (_validate_ring, _ring)}
