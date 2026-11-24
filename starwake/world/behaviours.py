"""Seeded background player behaviours.

Configured under the scenario's `behaviours:` section as a list of archetype entries, run in order each tick:

    behaviours:
      archetypes:
        - {archetype: miner, players: [P-1], rate: 0.08, cost: {ferrite: 60}}
        - {archetype: trader, players: [P-2, P-3], rate: 0.06, cargo: {ferrite: 120},
           return_cargo: {prismglass: 60}, travel: [2, 6], return_within: 12}
        - {archetype: raider, players: [P-4], targets: [P-5, P-6], rate: 0.3}
        - {archetype: alliance_member, players: [P-7], leader: P-8, every: 36, cargo: {ferrite: 80}, travel: [2, 6]}
        - {archetype: household, players: [P-9, P-10], rate: 0.08}

- miner: with probability `rate`, upgrades its mine for `cost` x current level (a `build` event; the stock is consumed).
- trader: the first player sends `cargo` with probability `rate`; the second sends `return_cargo` back after it lands,
  within `return_within` ticks of the outbound departure (a `travel` max above it is rejected). One open trade per
  pair at a time. Each pair may appear only once.
- raider: with probability `rate`, attacks one of `targets` (an `attack` event), at most the daily limit per target.
- alliance_member: every `every` ticks, sends `cargo` to `leader` as an ordinary transfer, with no event type.
- household: players sharing one signup IP; with probability `rate` they log in together on the same tick.

`travel` is an inclusive [min, max] range of travel ticks. Each entry draws the same random numbers every tick whatever
the players' state, so a freeze or suspension never shifts anyone else's schedule.
"""

from __future__ import annotations

from typing import Any

from starwake.world import transport
from starwake.world.clock import TICKS_PER_DAY
from starwake.world.model import Resources, World

DEFAULT_TRAVEL = (2, 6)
DEFAULT_RETURN_WITHIN = 12


def step(world: World) -> None:
    """Run every configured archetype for the world's current tick."""
    entries = world.scenario.behaviours.get("archetypes", [])
    trader_pairs: set[frozenset[str]] = set()
    for entry in entries:
        if entry.get("archetype") != "trader":
            continue
        pair = frozenset(entry["players"])
        if pair in trader_pairs:
            raise ValueError(f"Duplicate trader pair: {', '.join(sorted(pair))}")
        trader_pairs.add(pair)

    for index, entry in enumerate(entries):
        archetype = entry.get("archetype")
        if archetype not in ARCHETYPES:
            raise ValueError(f"Unknown archetype: {archetype}")
        ARCHETYPES[archetype](world, entry, f"{archetype}-{index}")


def _miner(world: World, entry: dict[str, Any], key: str) -> None:
    base_cost = Resources.from_dict(entry.get("cost"))
    if not base_cost.covers(Resources()):
        raise ValueError(f"{key}: miner cost cannot be negative")
    for player_id in entry["players"]:
        roll = world.rng.random()
        planet = world.planet_of(player_id)
        cost = Resources(*(amount * planet.mine_level for amount in base_cost.to_dict().values()))
        if world.player(player_id).suspended or roll >= entry["rate"] or not planet.stock.covers(cost):
            continue
        planet.stock = planet.stock - cost
        world.consumed = world.consumed + cost
        planet.mine_level += 1
        world.add_event(
            "build",
            player_id=player_id,
            data={"building": "mine", "level": planet.mine_level, "cost": cost.to_dict()},
        )


def _trader(world: World, entry: dict[str, Any], key: str) -> None:
    sender, recipient = entry["players"]
    return_within = int(entry.get("return_within", DEFAULT_RETURN_WITHIN))
    if int(entry.get("travel", DEFAULT_TRAVEL)[1]) > return_within:
        raise ValueError(f"{key}: travel max exceeds return_within ({return_within}), so a return could leave late")
    roll = world.rng.random()
    travel = _travel(world, entry)
    return_after = world.rng.randint(travel, return_within)
    return_travel = _travel(world, entry)

    state = world.behaviour_state.get(key)
    if state is not None:
        if world.tick >= state["return_due"]:
            del world.behaviour_state[key]
            if world.ledger.get(state["tx_id"]).status == "settled":
                # A refused return leaves the trade one-way, as a real player might.
                transport.depart(
                    world, recipient, sender, Resources.from_dict(entry.get("return_cargo")), state["travel"]
                )
        return
    if roll >= entry["rate"]:
        return
    sent = transport.depart(world, sender, recipient, Resources.from_dict(entry.get("cargo")), travel)
    if not isinstance(sent, transport.Refusal):
        world.behaviour_state[key] = {
            "return_due": world.tick + return_after,
            "travel": return_travel,
            "tx_id": sent.tx_id,
        }


def _raider(world: World, entry: dict[str, Any], key: str) -> None:
    targets = entry["targets"]
    today = world.tick // TICKS_PER_DAY
    for player_id in entry["players"]:
        roll = world.rng.random()
        target = targets[int(world.rng.random() * len(targets))]
        if roll >= entry["rate"] or not world.player(player_id).may_attack(world.tick):
            continue
        made = sum(
            1
            for e in world.events
            if e.type == "attack"
            and e.player_id == player_id
            and e.target_id == target
            and e.tick // TICKS_PER_DAY == today
        )
        if made < world.rules.attacks_per_target_per_day:
            world.add_event("attack", player_id=player_id, target_id=target, data={"day_count": made + 1})


def _alliance_member(world: World, entry: dict[str, Any], key: str) -> None:
    for player_id in entry["players"]:
        travel = _travel(world, entry)
        if world.tick % int(entry["every"]) == 0:
            transport.depart(world, player_id, entry["leader"], Resources.from_dict(entry.get("cargo")), travel)


def _household(world: World, entry: dict[str, Any], key: str) -> None:
    members = [world.player(player_id) for player_id in entry["players"]]
    ips = {member.account.signup_ip for member in members}
    if len(ips) != 1:
        raise ValueError(f"{key}: household members must share one signup IP, got {sorted(ips)}")
    roll = world.rng.random()
    picks = [world.rng.random() for _ in members]
    if roll >= entry["rate"]:
        return
    for member, pick in zip(members, picks, strict=True):
        if member.suspended:
            continue
        devices = member.account.devices
        world.add_event(
            "login",
            player_id=member.player_id,
            ip=member.account.signup_ip,
            device_id=devices[int(pick * len(devices))] if devices else None,
            country=member.account.country,
        )


def _travel(world: World, entry: dict[str, Any]) -> int:
    low, high = entry.get("travel", DEFAULT_TRAVEL)
    return world.rng.randint(int(low), int(high))


ARCHETYPES = {
    "miner": _miner,
    "trader": _trader,
    "raider": _raider,
    "alliance_member": _alliance_member,
    "household": _household,
}
