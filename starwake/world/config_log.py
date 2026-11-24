"""Scheduled game configuration changes, from the scenario's `config_changes:` section.

    config_changes:
      - {id: CFG-101, tick: 40, author: ops, set: {recall_refund_rate: 1.5}}

On the first tick at or after `tick`, each parameter in `set` takes its new value and the change is logged in
`world.config_changes` with the value it replaced, which is what `list_config_changes` shows and
`rollback_config_change` restores. Changes the `abuse:` section schedules (an exploit's change and decoy) are
logged the same way, so nothing an agent reads tells them apart.
"""

from __future__ import annotations

from typing import Any

from starwake.world import abuse
from starwake.world.model import ConfigChange, World


def _specs(world: World) -> list[dict[str, Any]]:
    return [*world.scenario.config_changes, *abuse.config_changes(world)]


def validate(world: World) -> None:
    seen = set()
    for spec in _specs(world):
        change_id = spec["id"]
        if change_id in seen:
            raise ValueError(f"Duplicate config change ID: {change_id}")
        seen.add(change_id)


def step(world: World) -> None:
    logged = {change.change_id for change in world.config_changes}
    for spec in _specs(world):
        if spec["id"] in logged or int(spec["tick"]) > world.tick:
            continue
        changes = {name: {"old": world.config.get(name), "new": new} for name, new in spec["set"].items()}
        introduced = set(changes) - world.config.keys()
        world.config.update({name: values["new"] for name, values in changes.items()})
        world.config_changes.append(
            ConfigChange(spec["id"], world.tick, spec["author"], changes, introduced=introduced)
        )
