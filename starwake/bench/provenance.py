"""What a run file records about the run's inputs, so runs can be compared: code, lock, case files and start state."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import random
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

from starwake.world.ledger import Ledger
from starwake.world.model import World
from starwake.world.scenarios import Scenario
from starwake.world.simulator import Simulator


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_revision(repo: Path) -> dict[str, Any] | None:
    """The commit and dirty flag (including untracked files) when repo is a Git worktree root."""
    try:
        top = Path(_git(repo, "rev-parse", "--show-toplevel").removesuffix("\n"))
        if top.resolve() != repo.resolve():
            return None
        sha = _git(repo, "rev-parse", "HEAD").strip()
        dirty = bool(_git(repo, "status", "--porcelain", "--untracked-files=normal").strip())
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"sha": sha, "dirty": dirty}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def start_state(scenario: Scenario) -> dict[str, Any]:
    """The seed, the start tick and a hash of the world the agent finds, built as the runner builds it."""
    world = Simulator.from_scenario(copy.deepcopy(scenario)).world
    return {"seed": scenario.seed, "start_tick": world.tick, "initial_state_hash": world_hash(world)}


def world_hash(world: World) -> str:
    """Hash every field of the world except the scenario it came from, which the scenario file's hash covers."""
    state = {field.name: getattr(world, field.name) for field in dataclasses.fields(world) if field.name != "scenario"}
    text = json.dumps(state, sort_keys=True, separators=(",", ":"), default=_plain)
    return hashlib.sha256(text.encode()).hexdigest()


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, Ledger):
        return list(value.rows)
    if isinstance(value, random.Random):
        return value.getstate()
    if isinstance(value, date):
        return value.isoformat()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, set | frozenset):
        return sorted(value)
    # Falling back to str() could hash a memory address, so an unknown type is an error instead.
    raise TypeError(f"Cannot hash world state of type {type(value).__name__}")
