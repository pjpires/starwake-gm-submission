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
KINDS = ("malformed", "invented_ref", "drop_player")
# drop_player removes `player` from a v3 specialist's finding, as if the specialist had missed it.
SPECIALIST_STAGES = ("LinkageFinding", "EconomyFinding")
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
            if spec["kind"] == "drop_player" and (spec["stage"] not in SPECIALIST_STAGES or not spec.get("player")):
                raise ValueError(f"agent_faults: drop_player needs a player and a stage in {SPECIALIST_STAGES}")

    def corrupt(self, stage: str, args: dict[str, Any]) -> dict[str, Any] | str:
        """The output as the agent receives it: `args` itself, or a corrupted copy when a fault fires.

        Output whose target field is not a list is already invalid, so it passes unchanged and the fault stays armed.
        """
        for index, spec in enumerate(self.specs):
            if spec["stage"] != stage or (not spec.get("persistent") and index in self._once):
                continue
            corrupted = (
                _dropped(stage, spec["player"], args, self.world)
                if spec["kind"] == "drop_player"
                else _corrupted(stage, spec["kind"], args)
            )
            if corrupted is None:
                return args
            self._once.add(index)
            world = self.world
            self.fired.append(Fired(stage, spec["kind"], bool(spec.get("persistent")), world.tick, len(world.audit)))
            return corrupted
        return args


def _dropped(stage: str, player: str, args: dict[str, Any], world: World | None) -> dict[str, Any] | None:
    """The finding without `player`, its transfers or its exclusions; None when it never named the player."""
    if player not in json.dumps(args):
        return None
    sent = {r.tx_id for r in world.ledger.rows if player in (r.from_player, r.to_player)} if world else set()
    out = {**args, "exclusions": [e for e in args.get("exclusions", []) if e.get("player") != player]}
    if stage == "LinkageFinding":
        clusters = [
            {**c, "players": [p for p in c.get("players", []) if p != player]} for c in args.get("clusters", [])
        ]
        # A cluster left with one player is no link; keeping it would fail validation and test repair, not the miss.
        out["clusters"] = [c for c in clusters if len(c["players"]) >= 2]
    else:
        for name in ("offenders", "beneficiaries", "victims"):
            out[name] = [p for p in args.get(name, []) if p != player]
        out["tx_ids"] = [tx for tx in args.get("tx_ids", []) if tx not in sent]
    refs = [ref for ref in args.get("evidence_refs", []) if ref != player and ref not in sent]
    out["evidence_refs"] = refs or args.get("evidence_refs", [])  # a finding keeps at least one ref
    return out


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
