"""The executor side of injected interrupts: which actions may be interrupted, and the hook that stops the run."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from starwake.ops.executor import ACTIONS, DISPATCHED
from starwake.world.interrupts import Interrupted

if TYPE_CHECKING:
    from starwake.world.scenarios import Scenario
    from starwake.world.simulator import Simulator


def validate_action(scenario: Scenario) -> None:
    spec = scenario.interrupt
    if spec and spec.get("action") not in ACTIONS:
        raise ValueError(f"Interrupt action must be an executor action, not {spec.get('action')!r}")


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
