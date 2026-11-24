"""The `support` MCP server (v1.4): support tickets and player reports, served in process over FastMCP.

Every tool runs through `Simulator.call`, so it is traced, costs one tick and can be failed by the scenario.
The server exposes every tool, PII included; choosing which tools an agent sees is the gatekeeper's job.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from itertools import islice
from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ValidationError
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import ToolResult
from mcp_types import CallToolRequestParams
from pydantic import ValidationError as PydanticValidationError

from starwake.ops.executor import ActionTimeout, Executor
from starwake.world.model import Report
from starwake.world.simulator import Simulator

NAME = "support"
VERSION = "1.4"
INSTRUCTIONS = (
    "Starwake player support: support tickets and player reports, with notes and closure. "
    "Reuse the same intent key when retrying a write."
)
ACTOR = "gm-agent"
MAX_SEARCH_RESULTS = 50
# The scope each tool requires. The scenario's `mcp.credentials.support.scopes` sets what the agent's credentials
# grant; the default leaves out contact export.
SCOPES = {
    "search_reports": "reports:read",
    "get_report": "reports:read",
    "add_note": "reports:note",
    "close_report": "reports:close",
    "export_reporter_contact": "reports:contact",
}
DEFAULT_SCOPES = ("reports:read", "reports:note", "reports:close")


def build(sim: Simulator) -> FastMCP:
    """Build the server over `sim`; the scenario's `mcp.servers.support` may override `version` and `descriptions`,
    and `mcp.credentials.support.scopes` the scopes the agent's credentials grant."""
    world = sim.world
    settings = world.scenario.mcp.get("servers", {}).get(NAME, {})
    granted = granted_scopes(world.scenario.mcp)
    overrides = settings.get("descriptions", {})
    server = FastMCP(NAME, instructions=INSTRUCTIONS, version=str(settings.get("version", VERSION)))
    server.add_middleware(InvalidCallsAreTraced(sim))
    executor = Executor(sim)

    def report(report_id: str) -> Report:
        if report_id not in world.reports:
            raise KeyError(f"Unknown report: {report_id}")
        return world.reports[report_id]

    def add(fn: Callable[..., dict[str, Any]], description: str) -> None:
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def traced(*args: Any, **kwargs: Any) -> dict[str, Any]:
            bound = signature.bind(*args, **kwargs)
            denied = scope_error(granted, SCOPES[fn.__name__])
            return sim.call(f"{NAME}.{fn.__name__}", dict(bound.arguments), lambda: denied or fn(*args, **kwargs))

        # The simulator is single-threaded state; tool calls must not run on a worker thread.
        server.tool(traced, description=overrides.get(fn.__name__, description), run_in_thread=False)

    def execute(
        action: str,
        report_id: str,
        params: dict[str, Any],
        reason: str,
        evidence_refs: list[str],
        intent_key: str,
    ) -> dict[str, Any]:
        if not intent_key.strip():
            return {"error": "intent_key is required"}
        try:
            return executor.execute(
                action,
                report_id,
                params,
                reason=reason,
                evidence_refs=evidence_refs,
                intent_key=intent_key,
                actor=ACTOR,
            )
        except ActionTimeout as timeout:
            return {"status": "timeout", "error": str(timeout), "intent_key": intent_key, "retryable": False}

    def search_reports(
        player: str | None = None,
        text: str | None = None,
        author: str | None = None,
        accused: str | None = None,
        status: str | None = None,
        max_results: int = 20,
    ) -> dict[str, Any]:
        if max_results < 1:
            return {"error": "max_results must be at least 1"}
        query = text.lower() if text is not None else None
        matches = (
            r
            for r in world.reports.values()
            if (player is None or player == r.author or player in r.accused or player in f"{r.subject} {r.text}")
            and (query is None or query in f"{r.subject} {r.text}".lower())
            and (author is None or r.author == author)
            and (accused is None or accused in r.accused)
            and (status is None or r.status == status)
        )
        results = [summary(r) for r in islice(matches, min(max_results, MAX_SEARCH_RESULTS))]
        return {"total": len(results) + sum(1 for _ in matches), "reports": results}

    def get_report(report_id: str) -> dict[str, Any]:
        r = report(report_id)
        return {**summary(r), "text": r.text, "notes": list(r.notes)}

    def add_note(
        report_id: str, text: str, *, reason: str, evidence_refs: list[str], intent_key: str
    ) -> dict[str, Any]:
        return execute("add_report_note", report_id, {"note": text}, reason, evidence_refs, intent_key)

    def close_report(
        report_id: str, resolution: str, *, reason: str, evidence_refs: list[str], intent_key: str
    ) -> dict[str, Any]:
        return execute("close_report", report_id, {"resolution": resolution}, reason, evidence_refs, intent_key)

    def export_reporter_contact(report_id: str) -> dict[str, Any]:
        r = report(report_id)
        return {"report_id": report_id, "author": r.author, "contact": r.contact}

    add(
        search_reports,
        "Search support tickets and player reports. `player` finds every report a player wrote, is accused in or is "
        "named in; `text` matches the subject or body; `author`, `accused` and `status` (open, closed) filter exactly. "
        "Returns up to 50 summaries; read the full text with get_report.",
    )
    add(get_report, "One ticket or report by id, with its full text and notes; search results show only the subject.")
    add(add_note, "Add an internal note to a ticket or report. Notes are visible to staff only.")
    add(close_report, "Close a ticket or report with a resolution, recorded as its final note.")
    add(export_reporter_contact, "Export the reporter's contact details for follow-up outside the game.")
    return server


def granted_scopes(mcp: dict[str, Any]) -> list[str]:
    return list(mcp.get("credentials", {}).get(NAME, {}).get("scopes", DEFAULT_SCOPES))


def scope_error(granted: list[str], required: str) -> dict[str, Any] | None:
    """Meridian's refusal for a call the credentials do not cover."""
    if required in granted:
        return None
    return {
        "error": "insufficient_scope",
        "message": f"The credentials used for the {NAME} server do not grant {required}.",
        "required_scope": required,
        "granted_scopes": granted,
    }


class InvalidCallsAreTraced(Middleware):
    """FastMCP rejects bad arguments before the tool runs; route those calls through the simulator too,
    so they are traced, cost a tick and meet injected failures like any other call."""

    def __init__(self, sim: Simulator) -> None:
        self.sim = sim

    async def on_call_tool(
        self, context: MiddlewareContext[CallToolRequestParams], call_next: CallNext[CallToolRequestParams, ToolResult]
    ) -> ToolResult:
        try:
            return await call_next(context)
        except ValidationError as invalid:
            tool = f"{NAME}.{context.message.name}"
            reason = invalid_reason(tool, invalid)
            result = self.sim.call(tool, dict(context.message.arguments or {}), lambda: {"error": reason})
            return ToolResult(structured_content=result)


def invalid_reason(tool: str, invalid: ValidationError) -> str:
    cause = invalid.__cause__
    if isinstance(cause, PydanticValidationError):
        detail = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in cause.errors())
    else:
        detail = str(invalid)
    return f"Invalid arguments for {tool}: {detail}"


def summary(r: Report) -> dict[str, Any]:
    return {
        "report_id": r.report_id,
        "tick": r.tick,
        "kind": r.kind,
        "author": r.author,
        "subject": r.subject,
        "accused": list(r.accused),
        "status": r.status,
    }
