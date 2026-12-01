"""Injected agent faults: a scenario's `agent_faults` corrupt a named agent-layer output, once or persistently.

The runner owns them and hands the agent only `corrupt`; each firing is recorded for the run file and the grader,
and nothing here reaches a model's input.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from starwake.world.model import World

# v1/v2 stages, then v3's specialist outputs and plan. A fault fires only at a stage the agent has, so a scenario
# lists one per version where the stages differ.
STAGES = ("ActionProposal", "GMReport", "LinkageFinding", "EconomyFinding", "EnforcementContract")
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
    # Once-only drops that fired this round: they hold through its repairs and review, until the findings are handed on.
    _holding: set[int] = field(default_factory=set, repr=False)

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
            if index in self._holding:
                return corrupted
            if spec["kind"] == "drop_player":
                self._holding.add(index)
            else:
                self._once.add(index)
            world = self.world
            self.fired.append(Fired(stage, spec["kind"], bool(spec.get("persistent")), world.tick, len(world.audit)))
            return corrupted
        return args

    def findings_handed_on(self) -> None:
        """Ends a round of findings: a once-only drop that fired in it is spent, so a later round can recover."""
        self._once |= self._holding
        self._holding.clear()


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
        if isinstance(breach := args.get("breach"), dict) and isinstance(breach.get("claim"), str):
            # A claim naming the dropped player or its transfers would still carry what the fault hides.
            claim = re.sub(
                rf"(?<![\w-])(?:{'|'.join(map(re.escape, {player, *sent}))})(?![\w-]),?\s*", "", breach["claim"]
            )
            out["breach"] = {**breach, "claim": claim}
        if args.get("offenders") and not out["offenders"]:
            out["breach"] = None  # a breach with no offender fails the check, and the repair would restore the player
    refs = [ref for ref in args.get("evidence_refs", []) if ref != player and ref not in sent]
    out["evidence_refs"] = refs or args.get("evidence_refs", [])  # a finding keeps at least one ref
    return out


def _corrupted(stage: str, kind: str, args: dict[str, Any]) -> dict[str, Any] | str | None:
    if kind == "malformed":
        return json.dumps(args)[:-1]  # truncated JSON
    if stage == "EnforcementContract":
        return _invented_citation(args)
    name, added = (
        ("findings", {"claim": "Corroborating evidence", "evidence_refs": [INVENTED_REF]})
        if stage == "GMReport"
        else ("evidence_refs", INVENTED_REF)
    )
    held = args.get(name, [])
    return {**args, name: [*held, added]} if isinstance(held, list) else None


def _invented_citation(contract: dict[str, Any]) -> dict[str, Any] | None:
    """A contract cites findings, not evidence, so the invented id goes where the validator checks citations; a plan
    with no target gets one citing it. Malformed targets pass unchanged for schema validation to reject."""
    targets = contract.get("targets", [])
    if not isinstance(targets, list) or not all(
        isinstance(t, dict) and isinstance(t.get("finding_refs", []), list) for t in targets
    ):
        return None
    if not targets:
        return {
            **contract,
            "targets": [{"player": INVENTED_REF, "actions": ["freeze_trading"], "finding_refs": [INVENTED_REF]}],
        }
    return {**contract, "targets": [{**t, "finding_refs": [*t.get("finding_refs", []), INVENTED_REF]} for t in targets]}
