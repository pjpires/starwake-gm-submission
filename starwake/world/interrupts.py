"""Injected interrupts: the run stops right after an executor commit, and the world goes on without the agent.

    interrupt: {at: after_dispatch, action: suspend_player, call: 1, downtime_ticks: 40}

`after_dispatch` fires once the `call`th dispatch of `action` (default the first) has committed its effect and intent
record, before the response returns: the answer is lost, the effect is not. The runner then advances the world
`downtime_ticks` ticks, recorded as `world.downtime`; agents never do. A resumed run continues that world.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from starwake.world.model import World

if TYPE_CHECKING:
    from starwake.world.simulator import Simulator

KEYS = frozenset({"at", "action", "call", "downtime_ticks"})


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


def run_downtime(sim: Simulator) -> None:
    """Advance the world through the interrupt's downtime and save it, if the simulator checkpoints."""
    world = sim.world
    ticks = world.scenario.interrupt["downtime_ticks"]
    world.downtime = (world.tick, world.tick + ticks)
    sim.advance(ticks)
    sim.commit()
