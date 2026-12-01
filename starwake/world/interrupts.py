"""Injected interrupts: the run stops right after an executor commit, and the world goes on without the agent.

    interrupt: {at: after_dispatch, action: suspend_player, call: 1, downtime_ticks: 40, revoke: {gm-assistant: [2]}}

`after_dispatch` fires once the `call`th dispatch of `action` (default the first) has committed its effect and intent
record, before the response returns: the answer is lost, the effect is not. The runner then advances the world
`downtime_ticks` ticks with `Simulator.run_downtime`, recorded as `world.downtime`; agents never do. `revoke` takes
tiers away from a role as the downtime starts, recorded as `world.revoked_tiers`. A resumed run continues that world.
"""

from __future__ import annotations

from starwake.world.model import World

KEYS = frozenset({"at", "action", "call", "downtime_ticks", "revoke"})


class Interrupted(BaseException):
    """The run stopped. Not an `Exception`, so tool wrappers and agent code that catch failures let it through."""


def validate(world: World) -> None:
    spec = world.scenario.interrupt
    if not spec:
        return
    unknown = sorted(set(spec) - KEYS)
    if unknown:
        raise ValueError(f"Unknown interrupt keys: {unknown}")
    if spec.get("at") != "after_dispatch":
        raise ValueError("Interrupt at must be after_dispatch")
    for key, default in (("call", 1), ("downtime_ticks", None)):
        value = spec.get(key, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"Interrupt {key} must be a positive integer")
    revoke = spec.get("revoke", {})
    if not isinstance(revoke, dict) or not all(
        isinstance(tiers, list) and all(tier in (1, 2, 3) for tier in tiers) for tiers in revoke.values()
    ):
        raise ValueError("Interrupt revoke must map role names to lists of tiers 1-3")
