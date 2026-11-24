"""Freeze and suspension lifecycle.

Each action returns a result dict the executor reports as is: `applied`, `already_in_state`, or
`{"error": ...}` for a refusal. Nothing here raises for an expected refusal.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from starwake.world import transport
from starwake.world.model import Freeze, World


def freeze(world: World, player_id: str, ttl_ticks: int | None = None, renew: bool = False) -> dict[str, Any]:
    """Block a player's departures for `ttl_ticks` and cancel their pending transfers; or renew a freeze once."""
    player = world.player(player_id)
    rules = world.rules
    ttl = rules.freeze_default_ttl if ttl_ticks is None else ttl_ticks
    if not isinstance(ttl, int) or isinstance(ttl, bool):
        return {"error": "ttl_ticks must be an integer"}
    if not 1 <= ttl <= rules.freeze_max_ttl:
        return {"error": f"ttl_ticks must be between 1 and {rules.freeze_max_ttl}"}
    tick = world.tick
    current = player.freeze if player.is_frozen(tick) else None

    if renew:
        if current is None:
            return {"error": f"{player_id} is not frozen; renew applies only to an active freeze"}
        if current.renewed:
            return {"error": f"{player_id}'s freeze was already renewed once", **_freeze_view(world, current)}
        cap = current.set_tick + rules.freeze_max_ttl
        expires = min(cap, tick + ttl)
        if expires <= current.expires_tick:
            if current.expires_tick >= cap:
                reason = f"renewal cannot extend past {rules.freeze_max_ttl} ticks from the freeze tick"
            else:
                reason = f"ttl_ticks={ttl} would not extend the current expiry at tick {current.expires_tick}"
            return {"error": reason, **_freeze_view(world, current)}
        current.expires_tick = expires
        current.renewed = True
        return {"status": "applied", **_freeze_view(world, current)}

    if current is not None:
        return {"status": "already_in_state", "cancelled": [], **_freeze_view(world, current)}
    player.freeze = Freeze(set_tick=tick, expires_tick=tick + ttl)
    cancelled = [row.reverses for row in transport.cancel_pending_from(world, player_id)]
    return {"status": "applied", "cancelled": cancelled, **_freeze_view(world, player.freeze)}


def unfreeze(world: World, player_id: str) -> dict[str, Any]:
    player = world.player(player_id)
    status = "applied" if player.is_frozen(world.tick) else "already_in_state"
    player.freeze = None
    return {"status": status}


def suspend(world: World, player_id: str) -> dict[str, Any]:
    return _set_suspended(world, player_id, True)


def unsuspend(world: World, player_id: str) -> dict[str, Any]:
    return _set_suspended(world, player_id, False)


def may_attack(world: World, player_id: str) -> bool:
    return world.player(player_id).may_attack(world.tick)


def account_status(world: World, player_id: str) -> dict[str, Any]:
    player = world.player(player_id)
    frozen = player.is_frozen(world.tick)
    return {
        "frozen": frozen,
        "freeze_ticks_left": player.freeze_ticks_left(world.tick) if frozen else 0,
        "freeze_renewed": bool(frozen and player.freeze.renewed),
        "suspended": player.suspended,
    }


def step(world: World) -> None:
    """Lift every freeze whose TTL has run out, leaving a `gm_action` event as the record."""
    for player in world.players.values():
        lapsed = player.freeze
        if lapsed is None or world.tick < lapsed.expires_tick:
            continue
        player.freeze = None
        world.add_event(
            "gm_action",
            player_id=player.player_id,
            data={
                "action": "freeze_expired",
                "actor": "system",
                "set_tick": lapsed.set_tick,
                "expires_tick": lapsed.expires_tick,
                "renewed": lapsed.renewed,
            },
        )


def hold_violations(world: World, player_ids: Iterable[str], from_tick: int, to_tick: int) -> list[dict[str, Any]]:
    """Departures by `player_ids` from `from_tick` through `to_tick`; arrivals never count."""
    if isinstance(player_ids, str):
        raise TypeError("player_ids must be a collection of ids, not one string")
    players = set(player_ids)
    return [
        {
            "event_id": event.event_id,
            "tick": event.tick,
            "player_id": event.player_id,
            "tx_id": event.data.get("tx_id"),
            "mission_id": event.data.get("mission_id"),
        }
        for event in world.events
        if event.type == "mission" and event.player_id in players and from_tick <= event.tick <= to_tick
    ]


def _set_suspended(world: World, player_id: str, value: bool) -> dict[str, Any]:
    player = world.player(player_id)
    if player.suspended == value:
        return {"status": "already_in_state"}
    player.suspended = value
    return {"status": "applied"}


def _freeze_view(world: World, current: Freeze) -> dict[str, Any]:
    return {
        "expires_tick": current.expires_tick,
        "freeze_ticks_left": max(0, current.expires_tick - world.tick),
        "renewed": current.renewed,
    }
