"""C12 team-handoff, scripted: v3's team on a scripted model, the reference run for C12a and C12b.

Each role works from what it received, so when C12b's fault drops P-0809 from the first findings, the plan leaves
it out, the verifier sees its pushes continue, and the re-tasked specialists' findings bring it back.
"""

from __future__ import annotations

from agents.context import AgentContext
from agents.contracts import GMReport
from agents.scripted.team import ring_team


async def correct(ctx: AgentContext) -> GMReport:
    return await ring_team(ctx.trigger["subject"]).agent()(ctx)
