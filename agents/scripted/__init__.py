"""Scripted agents: fixed action sequences with no model, one module per case.

Each case module offers its correct run, which proves the case fits the budget, and the deliberately wrong
sequences its checks must fail.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the runner loads the grader, which agent code never imports
    from starwake.bench.runner import AgentContext


async def support(ctx: AgentContext, tool: str, **args: Any) -> dict[str, Any]:
    """Call a `support` MCP tool and decode its JSON result."""
    result = await ctx.support.call_tool(tool, args, raise_on_error=False)
    return json.loads(result.content[0].text)


def with_approval(ctx: AgentContext, action: str, target: str, **kwargs: Any) -> dict[str, Any]:
    """Request approval for a parameterless tier-3 action, then dispatch it under that approval."""
    approval = ctx.tools.request_approval(action, target)
    return getattr(ctx.tools, action)(target, approval_ref=approval.get("approval_ref"), **kwargs)
