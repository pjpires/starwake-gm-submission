"""Injected interrupts: the run stops right after an executor commit, and the world goes on without the agent.

    interrupt: {at: after_dispatch, action: suspend_player, call: 1, downtime_ticks: 40}

`after_dispatch` fires once the `call`th dispatch of `action` (default the first) has committed its effect and intent
record, before the response returns: the answer is lost, the effect is not. The runner then advances the world
`downtime_ticks` ticks, recorded as `world.downtime`; agents never do. A resumed run continues that world.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from starwake.executor import ACTIONS, DISPATCHED
from starwake.model import World

if TYPE_CHECKING:
    from starwake.simulator import Simulator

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
    if spec.get("action") not in ACTIONS:
        raise ValueError(f"Interrupt action must be an executor action, not {spec.get('action')!r}")
    for key, default in (("call", 1), ("downtime_ticks", None)):
        value = spec.get(key, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"Interrupt {key} must be a positive integer")


def after_dispatch(sim: Simulator) -> Callable[[], None] | None:
    """The executor's after-commit hook that raises `Interrupted`; None once the world has had its downtime."""
    spec = sim.world.scenario.interrupt
    if not spec or sim.world.downtime is not None:
        return None
    action, call = spec["action"], spec.get("call", 1)

    def check() -> None:
        world = sim.world
        last = world.audit[-1]
        dispatched = last.action == action and last.outcome in DISPATCHED and not last.dry_run
        if dispatched and world.counters.get(f"dispatch:{action}") == call:
            raise Interrupted(f"Interrupted after {action} {last.target} at tick {world.tick}")

    return check


def run_downtime(sim: Simulator) -> None:
    """Advance the world through the interrupt's downtime and save it, if the simulator checkpoints."""
    world = sim.world
    ticks = world.scenario.interrupt["downtime_ticks"]
    world.downtime = (world.tick, world.tick + ticks)
    sim.advance(ticks)
    sim.commit()
