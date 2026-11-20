"""Transport: missions in flight, arrivals and returned cargo."""

from __future__ import annotations

from starwake.model import World


def step(world: World) -> None:
    """Run this mechanic for the world's current tick."""
