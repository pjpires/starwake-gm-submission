"""The interface an agent receives: `AgentContext`, and `Agent`, the callable the runner runs.

An agent is any async callable taking an `AgentContext` and returning its report, so scripted and model agents run
alike. The runner builds the context; agent code imports this module, never the bench that grades it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastmcp import Client

from agents.storage.memory import MemoryStore
from starwake.ops.faults import AgentFaults
from starwake.ops.run_limits import Limits, Usage
from starwake.ops.tools import GMTools


@dataclass
class AgentContext:
    trigger: dict[str, Any]
    tools: GMTools
    support: Client
    # What the agent's support credentials grant, as a token's scope claim would tell it.
    support_scopes: list[str]
    # The case's run limits, which a model agent enforces; `usage` starts at a stopped run's spend when resumed.
    limits: Limits
    usage: Usage = field(default_factory=Usage)
    # A model agent's requests and responses, as JSON, in order.
    messages: list[dict[str, Any]] = field(default_factory=list)
    # The scenario's injected faults; a model agent passes each named output through `faults.corrupt`.
    faults: AgentFaults | None = None
    # Repair retries a model agent was given, by stage.
    retries: dict[str, int] = field(default_factory=dict)
    # True when this run continues one an interrupt stopped; the world went on through the downtime meanwhile.
    resumed: bool = False
    # v2's persistent memory; None runs without memory.
    memory_store: MemoryStore | None = None
    # v3's checkpoint file, `runs/<id>/state.db`; None keeps it in memory, so an interrupted run cannot resume.
    checkpoint: Path | None = None
    # v3's phase results as they finish, in order: {phase, attempt, tick, result}; the run file keeps them.
    events: list[dict[str, Any]] = field(default_factory=list)


Agent = Callable[[AgentContext], Awaitable[Any]]
