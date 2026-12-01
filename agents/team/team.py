"""What v3's phases share: the run's checkpoint, the ids the team has received, and its tool-call count.

Model roles run through the builder with every v2 layer on; code phases (enforcer, verifier) call tools
through `call`, which charges the same budget and records the same evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from agents import builder, pii
from agents.builder import Escalate, GMDeps, Role
from agents.context import AgentContext
from agents.memory_policy import MemoryPolicy
from agents.storage.checkpoint import CheckpointStore
from starwake.ops.executor import ACTIONS


@dataclass
class Team:
    model: Model
    settings: ModelSettings | None
    ctx: AgentContext
    checkpoint: CheckpointStore
    # Ids from successful tool results, across every role and code phase; checkpointed so a resumed run keeps them.
    received: set[str] = field(default_factory=set)
    sources: dict[str, set[str]] = field(default_factory=dict)
    pseudonymiser: pii.Pseudonymiser = field(default_factory=pii.Pseudonymiser)
    # Unverified notes any role recalled, id -> content: the memory keeper must check each.
    unverified: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.received |= set(self.checkpoint.get("received") or [])
        self.unverified |= self.checkpoint.get("unverified") or {}

    @property
    def tiers(self) -> list[int]:
        """The tiers the role held when last checked: at the start, then at each resume."""
        tiers = self.checkpoint.get("tiers")
        return [1, 2, 3] if tiers is None else tiers

    @property
    def tool_calls(self) -> int:
        return self.ctx.usage.tool_calls_budgeted or 0

    def allowance(self, role: Role) -> int:
        """The tool calls one run of `role` may make."""
        return max(1, int(self.ctx.limits.tool_calls * role.share))

    async def ask[OutputT: BaseModel](self, role: Role[OutputT], message: str) -> OutputT:
        """Run one model role over its tools; the ids it receives become the team's."""
        ctx = self.ctx
        # Ids received in earlier runs count as received before this run's first step.
        deps = GMDeps(
            ctx.tools,
            ctx.limits.tool_calls,
            received=dict.fromkeys(self.received, 0),
            tool_calls=self.tool_calls,
            sources={value: set(tools) for value, tools in self.sources.items()},
            checkpoint=self.checkpoint,
            close_report_id=role.close_report_id,
        )
        allowance = self.allowance(role)
        deps.role_call_limit = self.tool_calls + allowance
        if "get_rule" in role.tools:
            message += f"\n\n{builder.rulebook_sections()}"
        message += f"\n\nYou may make at most {allowance} tool calls for this part; then answer with what you have."
        if ctx.memory_store is not None:
            deps.memory_policy = MemoryPolicy(ctx.memory_store, ctx.tools.sim.clock)
        if role.writes and "correct_memory" in role.writes:
            deps.unverified = dict(self.unverified)
            # Recalled by another role before this run's first step, so the keeper may correct them.
            deps.recalled = dict.fromkeys(self.unverified, 0) | deps.recalled
        try:
            return await builder.run_agent(
                self.model, self.settings, ctx, deps, message, layers=True, role=role, pseudonymiser=self.pseudonymiser
            )
        finally:
            self._keep(deps.received, deps.sources)
            if deps.unverified.keys() - self.unverified.keys():
                self.unverified = {**deps.unverified, **self.unverified}
                self.checkpoint.put("unverified", self.unverified)

    def call(self, tool: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """A tool call made by code, charged to the run's tool-call limit like a model's."""
        ctx = self.ctx
        if self.tool_calls >= ctx.limits.tool_calls:
            raise Escalate("tool_call_limit_reached")
        ctx.usage.tool_calls_budgeted = self.tool_calls + 1
        result = getattr(ctx.tools, tool)(*args, **kwargs)
        if isinstance(result, dict) and "error" not in result:
            kind = "propose_action" if tool in ACTIONS else tool
            received = dict.fromkeys(builder.evidence(kind, result), 0)
            self._keep(received, {value: {tool} for value in received})
        return result

    def _keep(self, received: dict[str, int], sources: dict[str, set[str]]) -> None:
        self.received |= set(received)
        for value, tools in sources.items():
            self.sources.setdefault(value, set()).update(tools)
        self.checkpoint.put("received", sorted(self.received))

    def unreceived(self, ids: list[str], what: str) -> list[str]:
        return [f"{what} {value!r} is not in a tool result the team received" for value in ids if value not in self]

    def __contains__(self, value: object) -> bool:
        return value in self.received
