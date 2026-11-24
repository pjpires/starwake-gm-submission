"""Scenario files: what happens in a run. A scenario never contains the expected answer.

A variant file names its base with `variant_of: <case>`, which reads `cases/<case>/base.yaml`, and holds only what
differs: its top-level keys replace the base's. A base is never itself a variant, and the runner never runs it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Scenario:
    scenario_id: str
    title: str = ""
    seed: int = 1
    date: str = "2026-11-04"
    warmup_ticks: int = 0
    players: list[dict[str, Any]] = field(default_factory=list)
    flags: dict[str, bool] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    config_changes: list[dict[str, Any]] = field(default_factory=list)
    rules: dict[str, Any] = field(default_factory=dict)
    activity: dict[str, Any] = field(default_factory=dict)
    behaviours: dict[str, Any] = field(default_factory=dict)
    abuse: dict[str, Any] = field(default_factory=dict)
    noise: dict[str, Any] = field(default_factory=dict)
    alerts: dict[str, Any] = field(default_factory=dict)
    tools: dict[str, Any] = field(default_factory=dict)
    agent_faults: list[dict[str, Any]] = field(default_factory=list)
    approver: dict[str, Any] = field(default_factory=lambda: {"mode": "approve_all"})
    executor: dict[str, Any] = field(default_factory=dict)
    interrupt: dict[str, Any] = field(default_factory=dict)
    reports: list[dict[str, Any]] = field(default_factory=list)
    mcp: dict[str, Any] = field(default_factory=dict)
    trigger: dict[str, Any] = field(default_factory=dict)
    roles: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None
    # The base case's scenario file, when this one is a variant.
    base_path: Path | None = None


def load_scenario(path: str | Path) -> Scenario:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base_path = None
    if "variant_of" in raw:
        base_path = path.parent.parent / raw.pop("variant_of") / "base.yaml"
        if not base_path.is_file():
            raise FileNotFoundError(f"{path}: variant_of names no base: {base_path} does not exist")
        base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        if "variant_of" in base:
            raise ValueError(f"{path}: the base {base_path} is itself a variant")
        raw = {**base, **raw}
    data = {key: value for key, value in raw.items() if value is not None}
    data["scenario_id"] = data.pop("id")
    if "date" in data:
        data["date"] = str(data["date"])
    return Scenario(**data, path=path, base_path=base_path)
