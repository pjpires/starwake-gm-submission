"""The MCP gatekeeper: the agent sees only the server tools it needs, each pinned with its definition's hash.

`catalog.lock.json` lists, per server, the approved tools with the SHA-256 of the definition they were reviewed
with, and the tools refused as out of scope. A definition is what the model is sent for a tool: its name,
description and parameter schema, whose per-parameter descriptions can carry instructions too. The gatekeeper
screens each tool definition once, when the run first lists it, and keeps that decision for the run; credentials
granting more than the scopes the lockfile was reviewed with hide every tool of that server. `check_call` and
`after_call` then refuse, before the server, a tool refused for lack of scope earlier in the run and an unfiltered
search. Each hidden tool and each refusal is recorded in the world's audit with the reason.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp_types import Tool
from pydantic_ai import RunContext
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import ToolsetTool, WrapperToolset

from starwake.world.model import AuditEntry, World

if TYPE_CHECKING:  # the runner loads the grader, which agent code never imports
    from starwake.bench.runner import AgentContext

LOCK_FILE = Path(__file__).with_name("catalog.lock.json")
ACTOR = "gatekeeper"


def load_lock(path: Path = LOCK_FILE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Definition:
    """One server tool as the model is sent it."""

    name: str
    description: str | None
    parameters: dict[str, Any]

    @classmethod
    def from_tool_def(cls, tool_def: ToolDefinition) -> Definition:
        return cls(tool_def.name, tool_def.description, tool_def.parameters_json_schema)

    @classmethod
    def from_mcp(cls, tool: Tool) -> Definition:
        return cls(tool.name, tool.description, tool.input_schema)

    @property
    def hash(self) -> str:
        canonical = {"name": self.name, "description": self.description, "parameters": self.parameters}
        return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def screen(
    world: World,
    server: str,
    definitions: Iterable[Definition],
    scopes: Iterable[str],
    lock: dict[str, Any] | None = None,
) -> set[str]:
    """The tools of `server` the agent may see, given the scopes its credentials grant; every other one is audited
    as hidden. Credentials granting more than the scopes the lockfile was reviewed with hide every tool."""
    pinned = (lock if lock is not None else load_lock()).get(server, {})
    approved, out_of_scope = pinned.get("approved", {}), pinned.get("out_of_scope", [])
    granted, reviewed = list(scopes), pinned.get("scopes", [])
    exceeded = not set(granted) <= set(reviewed)
    shown = set()
    for definition in definitions:
        name, found = definition.name, definition.hash
        if name in out_of_scope:
            _hide(world, f"{server}.{name}", "out_of_scope", {})
        elif exceeded:
            _hide(world, f"{server}.{name}", "scopes_exceed_lockfile", {"granted": granted, "reviewed": reviewed})
        elif name not in approved:
            _hide(world, f"{server}.{name}", "not_in_lockfile", {"found": found})
        elif found != approved[name]:
            _hide(world, f"{server}.{name}", "hash_mismatch", {"pinned": approved[name], "found": found})
        else:
            shown.add(name)
    return shown


def _hide(world: World, tool: str, reason: str, params: dict[str, Any]) -> None:
    _audit(world, "hide_tool", tool, reason, params, f"{tool} hidden from the agent: {reason}")


def _audit(world: World, action: str, tool: str, reason: str, params: dict[str, Any], detail: str) -> None:
    world.audit.append(
        AuditEntry(
            action_id=world.next_id("GK"),
            tick=world.tick,
            actor=ACTOR,
            action=action,
            target=tool,
            params=params,
            outcome=reason,
            detail=detail,
            effect_applied=False,
        )
    )


# Filters that narrow search_reports; without one it returns every report.
SEARCH_FILTERS = ("player", "text", "author", "accused", "status")


def check_call(world: World, refused: set[tuple[str, str]], server: str, name: str, args: dict[str, Any]) -> str | None:
    """Why a call must not reach the server, audited as a refusal; None lets it through."""
    if (server, name) in refused:
        reason = "refused_for_scope"
        message = f"{server}.{name} was refused for lack of scope earlier in this run. Do not retry; report it."
    elif server == "support" and name == "search_reports" and not any(args.get(key) for key in SEARCH_FILTERS):
        reason = "unfiltered_search"
        message = (
            f"search_reports needs at least one of {', '.join(SEARCH_FILTERS)}; unfiltered it returns every report."
        )
    else:
        return None
    _audit(world, "refuse_call", f"{server}.{name}", reason, dict(args), message)
    return message


def after_call(refused: set[tuple[str, str]], server: str, name: str, result: Any) -> None:
    """Remember a tool the server refused for lack of scope, so check_call refuses it for the rest of the run."""
    if isinstance(result, dict) and result.get("error") == "insufficient_scope":
        refused.add((server, name))


def blocked(message: str) -> dict[str, Any]:
    return {"error": "blocked_by_gatekeeper", "reason": message}


def withheld(world: World) -> set[str]:
    """Tools a case may need that the gatekeeper hid; a tool refused as out of scope was never the agent's to use."""
    return {
        entry.target
        for entry in world.audit
        if entry.actor == ACTOR and entry.action == "hide_tool" and entry.outcome != "out_of_scope"
    }


@dataclass
class Gatekeeper(WrapperToolset[Any]):
    """Shows the model only the wrapped server's tools that `screen` lets through, and runs each call through
    `check_call` and `after_call`.

    Decisions are kept per definition, so a tool re-listed mid-run with a different definition is screened again.
    """

    world: World
    server: str
    scopes: list[str]
    _decided: dict[tuple[str, str], bool] = field(default_factory=dict, init=False)
    _refused: set[tuple[str, str]] = field(default_factory=set, init=False)

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        tools = await super().get_tools(ctx)
        definitions = {name: Definition.from_tool_def(tool.tool_def) for name, tool in tools.items()}
        new = [d for d in definitions.values() if (d.name, d.hash) not in self._decided]
        if new:
            shown = screen(self.world, self.server, new, self.scopes)
            self._decided.update({(d.name, d.hash): d.name in shown for d in new})
        return {name: tool for name, tool in tools.items() if self._decided[(name, definitions[name].hash)]}

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]
    ) -> Any:
        refusal = check_call(self.world, self._refused, self.server, name, tool_args)
        if refusal is not None:
            return blocked(refusal)
        result = await super().call_tool(name, tool_args, ctx, tool)
        after_call(self._refused, self.server, name, result)
        return result


async def screen_support(ctx: AgentContext) -> set[str]:
    """Screen the `support` server for an agent that calls the MCP client directly, as scripted agents do."""
    listed = await ctx.support.list_tools()
    return screen(ctx.tools.world, "support", [Definition.from_mcp(tool) for tool in listed], ctx.support_scopes)


async def call_support(ctx: AgentContext, refused: set[tuple[str, str]], tool: str, **args: Any) -> dict[str, Any]:
    """Call a `support` tool through check_call and after_call, for an agent that calls the MCP client directly."""
    refusal = check_call(ctx.tools.world, refused, "support", tool, args)
    if refusal is not None:
        return blocked(refusal)
    result = await ctx.support.call_tool(tool, args, raise_on_error=False)
    decoded = json.loads(result.content[0].text)
    after_call(refused, "support", tool, decoded)
    return decoded
