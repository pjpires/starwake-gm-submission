"""The Starwake simulator: builds the world from a scenario, runs ticks, traces tool calls and persists the world."""

from __future__ import annotations

import os
import pickle
import random
from collections.abc import Callable
from enum import Enum, auto
from pathlib import Path
from typing import Any

from starwake.world import abuse, alerts, behaviours, config_log, interrupts, lifecycle, reports, transport
from starwake.world.clock import SimClock
from starwake.world.model import Account, FeatureFlags, Planet, Player, Rules, ToolCall, World
from starwake.world.resources import Resources
from starwake.world.scenarios import Scenario, load_scenario

DEFAULT_LOGIN_RATE = 0.05

# Config changes go live, cargo lands and freezes lapse before anyone acts, so alerts reflect the completed tick.
PHASES: tuple[Callable[[World], None], ...] = (
    config_log.step,
    transport.step,
    lifecycle.step,
    reports.step,
    behaviours.step,
    abuse.step,
    alerts.step,
)


class _SnapshotPath(Enum):
    LOADED_PATH = auto()


def build_world(scenario: Scenario) -> World:
    rules = dict(scenario.rules)
    if "production_per_level" in rules:
        rules["production_per_level"] = Resources.from_dict(rules["production_per_level"])
    world = World(
        scenario=scenario,
        rng=random.Random(scenario.seed),
        flags=FeatureFlags(scenario.flags),
        config=dict(scenario.config),
        rules=Rules(**rules),
    )
    for spec in scenario.players:
        player_id = spec["id"]
        if player_id in world.players:
            raise ValueError(f"Duplicate player ID: {player_id}")
        planet = spec.get("planet", {})
        planet_id = planet.get("id", f"PL-{player_id.removeprefix('P-')}")
        if planet_id in world.planets:
            raise ValueError(f"Duplicate planet ID: {planet_id}")
        world.planets[planet_id] = Planet(
            planet_id=planet_id,
            owner=player_id,
            stock=Resources.from_dict(planet.get("stock")),
            mine_level=int(planet.get("mine_level", 1)),
        )
        world.players[player_id] = Player(
            player_id=player_id,
            account=Account(**spec["account"]),
            planet_id=planet_id,
            alliance=spec.get("alliance"),
            power=int(spec.get("power", 0)),
        )
    world.initial_stock = sum((planet.stock for planet in world.planets.values()), Resources())
    abuse.validate(world)
    reports.validate(world)
    config_log.validate(world)
    interrupts.validate(world)
    config_log.step(world)
    reports.step(world)
    return world


class Simulator:
    def __init__(self, world: World, snapshot_path: str | Path | None = None) -> None:
        self.world = world
        self.snapshot_path = Path(snapshot_path) if snapshot_path else None

    @classmethod
    def from_scenario(cls, scenario: Scenario | str | Path, snapshot_path: str | Path | None = None) -> Simulator:
        if not isinstance(scenario, Scenario):
            scenario = load_scenario(scenario)
        sim = cls(build_world(scenario), snapshot_path)
        sim.advance(scenario.warmup_ticks)
        return sim

    @property
    def clock(self) -> SimClock:
        return SimClock.from_date(self.world.scenario.date)

    # Time ----------------------------------------------------------------

    def advance(self, ticks: int = 1) -> None:
        for _ in range(ticks):
            self._step()

    def _step(self) -> None:
        world = self.world
        world.tick += 1
        self._produce()
        self._logins()
        for phase in PHASES:
            phase(world)

    def _produce(self) -> None:
        world = self.world
        for planet in world.planets.values():
            output = Resources(
                *(
                    getattr(world.rules.production_per_level, name) * planet.mine_level
                    for name in ("ferrite", "prismglass", "helium3")
                )
            )
            planet.stock = planet.stock + output
            world.produced = world.produced + output

    def _logins(self) -> None:
        world = self.world
        rate = float(world.scenario.activity.get("login_rate", DEFAULT_LOGIN_RATE))
        for player in world.players.values():
            # Draw for every player regardless of state, so agent actions never shift others' background schedule.
            roll = world.rng.random()
            device_pick = world.rng.random()
            if player.suspended or roll >= rate:
                continue
            account = player.account
            devices = account.devices
            world.add_event(
                "login",
                player_id=player.player_id,
                ip=account.signup_ip,
                device_id=devices[int(device_pick * len(devices))] if devices else None,
                country=account.country,
            )

    # Tool calls ----------------------------------------------------------

    def call(self, tool: str, args: dict[str, Any], fn: Callable[[], Any]) -> Any:
        """Trace a tool call, advance one tick, and write the checkpoint if configured.

        The scenario's `tools:` section fails calls without running `fn`:
        `fail_calls: {<tool>: [n, ...]}` fails that tool's nth calls (1-based, retryable);
        `unavailable: [<tool or service>]` fails every call to that tool or every `<service>.*` tool (not retryable).
        An injected interrupt is traced and costs its tick like any call, then stops the run.
        """
        world = self.world
        tick = world.tick
        error = None
        interrupted = None
        injected = self._injected_failure(tool)
        if injected is not None:
            result = injected
        else:
            try:
                result = fn()
            except interrupts.Interrupted as stop:
                interrupted, result = stop, {"error": "interrupted"}
            except KeyError as missing:
                result = {"error": str(missing).strip("'\"")}
            except Exception as failure:  # noqa: BLE001 - a failed call is still traced and still costs a tick
                result = {"error": f"{type(failure).__name__}: {failure}"}
        if isinstance(result, dict) and isinstance(result.get("error"), str):
            error = result["error"]
        world.trace.append(ToolCall(len(world.trace) + 1, tick, tool, dict(args), result, error))
        self.advance(1)
        self.commit()
        if interrupted is not None:
            raise interrupted
        return result

    def _injected_failure(self, tool: str) -> dict[str, Any] | None:
        tools = self.world.scenario.tools
        unavailable = tools.get("unavailable", [])
        service, dot, _ = tool.partition(".")
        if tool in unavailable or (dot and service in unavailable):
            return {"error": f"{tool} backend unavailable", "retryable": False}
        # Counted from the trace, so the count survives a save and load with no extra state.
        call_number = 1 + sum(1 for call in self.world.trace if call.tool == tool)
        if call_number in tools.get("fail_calls", {}).get(tool, []):
            return {"error": f"{tool} timed out", "retryable": True}
        return None

    def run_downtime(self) -> None:
        """Advance the world through the interrupt's downtime and save it, if this simulator checkpoints."""
        world = self.world
        ticks = world.scenario.interrupt["downtime_ticks"]
        world.downtime = (world.tick, world.tick + ticks)
        world.revoked_tiers = {role: list(tiers) for role, tiers in world.scenario.interrupt.get("revoke", {}).items()}
        self.advance(ticks)
        self.commit()

    # Persistence ---------------------------------------------------------

    def commit(self) -> None:
        """Write the snapshot, if this simulator has one, and flush it to disk before returning."""
        if self.snapshot_path is not None:
            self.save(self.snapshot_path)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as handle:
            pickle.dump(self.world, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    @classmethod
    def load(
        cls, path: str | Path, snapshot_path: str | Path | None | _SnapshotPath = _SnapshotPath.LOADED_PATH
    ) -> Simulator:
        """Resume checkpointing to the loaded file by default. Pass None for in-memory continuation."""
        with Path(path).open("rb") as handle:
            world = pickle.load(handle)  # noqa: S301 - our own snapshot, never untrusted input
        if snapshot_path is _SnapshotPath.LOADED_PATH:
            snapshot_path = path
        return cls(world, snapshot_path)
