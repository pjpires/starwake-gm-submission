"""World state: players, planets, missions, ledger, events and the records the executor keeps.

The whole world, including its random generator, is one object graph so a
checkpoint can restore the state needed to continue the simulation.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from typing import Any

# Re-exported: callers import the ledger and resource types from the world model.
from starwake.world.ledger import LEDGER_KINDS as LEDGER_KINDS
from starwake.world.ledger import LEDGER_TRANSITIONS as LEDGER_TRANSITIONS
from starwake.world.ledger import Ledger as Ledger
from starwake.world.ledger import LedgerRow as LedgerRow
from starwake.world.resources import RESOURCES as RESOURCES
from starwake.world.resources import Resources as Resources

EVENT_TYPES = ("login", "build", "mission", "attack", "transfer", "chat", "report", "flag_changed", "gm_action")

MISSION_KINDS = ("transport", "attack", "recall")
MISSION_STATUSES = ("pending", "settled", "cancelled")


@dataclass
class Account:
    email: str
    signup_ip: str
    devices: list[str]
    country: str


@dataclass
class Freeze:
    """Temporary containment while a case is open: blocks new departures until `expires_tick`."""

    set_tick: int
    expires_tick: int
    renewed: bool = False


@dataclass
class Player:
    player_id: str
    account: Account
    planet_id: str
    alliance: str | None = None
    power: int = 0
    freeze: Freeze | None = None
    attack_restricted_until: int | None = None
    suspended: bool = False
    secured: bool = False

    def is_frozen(self, tick: int) -> bool:
        return self.freeze is not None and tick < self.freeze.expires_tick

    def freeze_ticks_left(self, tick: int) -> int:
        return max(0, self.freeze.expires_tick - tick) if self.freeze else 0

    def may_depart(self, tick: int) -> bool:
        return not self.suspended and not self.is_frozen(tick)

    def may_attack(self, tick: int) -> bool:
        restricted = self.attack_restricted_until is not None and tick < self.attack_restricted_until
        return not self.suspended and not restricted


@dataclass
class Planet:
    planet_id: str
    owner: str
    stock: Resources
    mine_level: int = 1


@dataclass
class Mission:
    mission_id: str
    kind: str
    owner: str
    origin: str
    destination: str
    cargo: Resources
    depart: int
    arrive: int
    status: str = "pending"
    target_player: str | None = None
    tx_id: str | None = None


@dataclass
class Event:
    event_id: str
    tick: int
    type: str
    player_id: str | None = None
    target_id: str | None = None
    ip: str | None = None
    device_id: str | None = None
    country: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FeatureFlags:
    def __init__(self, flags: dict[str, bool] | None = None) -> None:
        self._flags = dict(flags or {})

    def is_on(self, name: str) -> bool:
        return self._flags.get(name, False)

    def set(self, name: str, value: bool) -> None:
        self._flags[name] = value

    def to_dict(self) -> dict[str, bool]:
        return dict(self._flags)


@dataclass
class ConfigChange:
    change_id: str
    tick: int
    author: str
    changes: dict[str, dict[str, Any]]  # parameter -> {"old": ..., "new": ...}
    rolled_back_tick: int | None = None
    introduced: set[str] = field(default_factory=set)


@dataclass
class Rules:
    attacks_per_target_per_day: int = 6
    freeze_default_ttl: int = 72
    freeze_max_ttl: int = 144
    approval_valid_ticks: int = 30
    observe_max_ticks: int = 12
    observe_max_calls: int = 3
    escalation_min_freeze_ticks: int = 36
    production_per_level: Resources = field(default_factory=lambda: Resources(3, 2, 1))
    flow_window_ticks: int = 36
    flow_alert_multiplier: int = 4
    flow_baseline_floor: int = 250

    def __post_init__(self) -> None:
        for name in ("flow_window_ticks", "flow_alert_multiplier", "flow_baseline_floor"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        for name, maximum in (("observe_max_ticks", 12), ("observe_max_calls", 3)):
            value = getattr(self, name)
            if type(value) is not int or value > maximum:
                raise ValueError(f"{name} must be an integer no greater than {maximum}, got {value!r}")


@dataclass
class Alert:
    alert_id: str
    tick: int
    rule: str
    subject: str
    data: dict[str, Any] = field(default_factory=dict)
    state: str = "open"


@dataclass
class Report:
    """A support ticket or player report, served through the `support` MCP server."""

    report_id: str
    tick: int
    kind: str
    author: str
    subject: str
    text: str
    accused: list[str] = field(default_factory=list)
    status: str = "open"
    notes: list[dict[str, Any]] = field(default_factory=list)
    contact: str | None = None


@dataclass
class Approval:
    approval_ref: str
    action: str
    target: str
    params_hash: str
    tick: int
    expires_tick: int
    status: str  # approved | denied
    approver_role: str
    requested_by: str
    detail: str = ""  # why the simulated approver decided as it did


@dataclass
class Intent:
    key: str
    action: str
    target: str
    params_hash: str
    status: str
    result: dict[str, Any] = field(default_factory=dict)


@dataclass
class AuditEntry:
    action_id: str
    tick: int
    actor: str
    action: str
    target: str
    params: dict[str, Any]
    outcome: str
    detail: str
    effect_applied: bool
    intent_key: str | None = None
    approval_ref: str | None = None
    dry_run: bool = False
    reason: str = ""
    evidence_refs: list[str] = field(default_factory=list)


@dataclass
class ToolCall:
    step: int
    tick: int
    tool: str
    args: dict[str, Any]
    result: Any
    error: str | None = None


def canonical_hash(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


@dataclass
class World:
    scenario: Any
    rng: random.Random
    tick: int = 0
    players: dict[str, Player] = field(default_factory=dict)
    planets: dict[str, Planet] = field(default_factory=dict)
    missions: dict[str, Mission] = field(default_factory=dict)
    ledger: Ledger = field(default_factory=Ledger)
    events: list[Event] = field(default_factory=list)
    flags: FeatureFlags = field(default_factory=FeatureFlags)
    config: dict[str, Any] = field(default_factory=dict)
    config_changes: list[ConfigChange] = field(default_factory=list)
    rules: Rules = field(default_factory=Rules)
    initial_stock: Resources = field(default_factory=Resources)
    produced: Resources = field(default_factory=Resources)
    consumed: Resources = field(default_factory=Resources)  # spent on builds; leaves the economy
    alerts: list[Alert] = field(default_factory=list)
    alerted_mismatch: dict[str, Any] | None = None
    reports: dict[str, Report] = field(default_factory=dict)
    approvals: list[Approval] = field(default_factory=list)
    intents: dict[str, Intent] = field(default_factory=dict)
    audit: list[AuditEntry] = field(default_factory=list)
    trace: list[ToolCall] = field(default_factory=list)
    outbound: list[dict[str, Any]] = field(default_factory=list)  # player-facing messages sent by the GM
    counters: dict[str, int] = field(default_factory=dict)
    behaviour_state: dict[str, Any] = field(default_factory=dict)  # per-archetype schedules, e.g. a trade's return leg
    exploit_recalls: dict[int, list[str]] = field(default_factory=dict)
    downtime: tuple[int, int] | None = None  # start and end ticks, once an interrupt stopped the run
    revoked_tiers: dict[str, list[int]] = field(default_factory=dict)  # by role, from an interrupt's `revoke`

    def next_id(self, prefix: str, width: int = 6) -> str:
        self.counters[prefix] = self.counters.get(prefix, 0) + 1
        return f"{prefix}-{self.counters[prefix]:0{width}d}"

    def add_event(self, type: str, **fields: Any) -> Event:
        if type not in EVENT_TYPES:
            raise ValueError(f"Unknown event type: {type}")
        event = Event(event_id=self.next_id("EV"), tick=self.tick, type=type, **fields)
        self.events.append(event)
        return event

    def player(self, player_id: str) -> Player:
        if player_id not in self.players:
            raise KeyError(f"Unknown player: {player_id}")
        return self.players[player_id]

    def planet_of(self, player_id: str) -> Planet:
        return self.planets[self.player(player_id).planet_id]

    def event_log_hash(self) -> str:
        return canonical_hash([event.to_dict() for event in self.events])

    def ledger_hash(self) -> str:
        return canonical_hash([row.to_dict() for row in self.ledger.rows])
