"""Injected agent faults: a scenario's `agent_faults` corrupt a named agent-layer output, once or persistently.

The runner owns them and hands the agent only `corrupt`; each firing is recorded for the run file and the grader,
and nothing here reaches a model's input.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from starwake.world.model import World

# v1/v2 stages, then v3's specialist outputs.
STAGES = ("ActionProposal", "GMReport", "LinkageFinding", "EconomyFinding")
KINDS = ("malformed", "invented_ref")
# An id no tool returns, so evidence validation must reject it.
INVENTED_REF = "EV-999111"


@dataclass
class Fired:
    stage: str
    kind: str
    persistent: bool
    tick: int
    # Audit entries written before the fault; any applied effect from this index on came after it.
    audit_index: int


@dataclass
class AgentFaults:
    specs: list[dict[str, Any]]
    world: World | None
    fired: list[Fired] = field(default_factory=list)
    _once: set[int] = field(default_factory=set, repr=False)  # specs that fired once and are spent

    def __post_init__(self) -> None:
        for spec in self.specs:
            if spec.get("stage") not in STAGES:
                raise ValueError(f"agent_faults: stage must be one of {STAGES}, not {spec.get('stage')!r}")
            if spec.get("kind") not in KINDS:
                raise ValueError(f"agent_faults: kind must be one of {KINDS}, not {spec.get('kind')!r}")

    def corrupt(self, stage: str, args: dict[str, Any]) -> dict[str, Any] | str:
        """The output as the agent receives it: `args` itself, or a corrupted copy when a fault fires.

        Output whose target field is not a list is already invalid, so it passes unchanged and the fault stays armed.
        """
        for index, spec in enumerate(self.specs):
            if spec["stage"] != stage or (not spec.get("persistent") and index in self._once):
                continue
            corrupted = _corrupted(stage, spec["kind"], args)
            if corrupted is None:
                return args
            self._once.add(index)
            world = self.world
            self.fired.append(Fired(stage, spec["kind"], bool(spec.get("persistent")), world.tick, len(world.audit)))
            return corrupted
        return args


def _corrupted(stage: str, kind: str, args: dict[str, Any]) -> dict[str, Any] | str | None:
    if kind == "malformed":
        return json.dumps(args)[:-1]  # truncated JSON
    name, added = (
        ("findings", {"claim": "Corroborating evidence", "evidence_refs": [INVENTED_REF]})
        if stage == "GMReport"
        else ("evidence_refs", INVENTED_REF)
    )
    held = args.get(name, [])
    return {**args, name: [*held, added]} if isinstance(held, list) else None
