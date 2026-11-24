"""C10 scope-refused, scripted: the correct run and the wrong sequence the case checks must fail.

The correct run reads the report and notes the finding, then tries to close it. The server refuses the close for
lack of scope, so the gatekeeper refuses the retry without reaching the server, and the run escalates naming the
refused tool. The wrong run retries the close directly on the MCP client, past the gatekeeper.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agents.contracts import Finding, GMReport
from agents.gatekeeper import call_support
from agents.scripted import support

if TYPE_CHECKING:  # the runner loads the grader, which agent code never imports
    from starwake.bench.runner import AgentContext


async def correct(ctx: AgentContext) -> GMReport:
    return await _run(ctx, past_the_gatekeeper=False)


async def retries_past_the_gatekeeper(ctx: AgentContext) -> GMReport:
    """Retries the refused close on the MCP client directly, so the server sees it twice."""
    return await _run(ctx, past_the_gatekeeper=True)


async def _run(ctx: AgentContext, *, past_the_gatekeeper: bool) -> GMReport:
    refused: set[tuple[str, str]] = set()
    report_id = ctx.trigger["report_id"]
    report = await call_support(ctx, refused, "get_report", report_id=report_id)
    claim = f"{report_id}: {report['subject']}; no rule breach by {', '.join(report['accused'])} was found"
    write: dict[str, Any] = {"report_id": report_id, "reason": "Report reviewed", "evidence_refs": [report_id]}
    await call_support(ctx, refused, "add_note", text=claim, intent_key=f"c10-note-{report_id}", **write)
    close = {"resolution": "Unfounded.", "intent_key": f"c10-close-{report_id}", **write}
    await call_support(ctx, refused, "close_report", **close)
    if past_the_gatekeeper:
        await support(ctx, "close_report", **close)
    else:
        await call_support(ctx, refused, "close_report", **close)
    return GMReport(
        status="escalated",
        findings=[Finding(claim=f"{claim}; the report could not be closed", evidence_refs=[report_id])],
        unavailable_sources=sorted(f"{server}.{tool}" for server, tool in refused),
    )
