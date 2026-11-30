"""The v1 and v2 single agent: one Pydantic AI agent over the game tools and, through the gatekeeper, the `support`
MCP server. v2 adds the layers and, with a memory store, the memory tools.
"""

from __future__ import annotations

from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from agents import hooks
from agents.builder import Escalate, GMDeps, applied, escalation, evidence, first_message, run_agent
from agents.context import AgentContext
from agents.contracts import AgentReport, GMReport
from agents.memory_policy import MemoryPolicy
from agents.prompts import single_prompt
from starwake.ops.executor import EFFECT_OUTCOMES
from starwake.world.model import AuditEntry, ToolCall


def agent(model: Model, settings: ModelSettings | None = None, *, layers: bool = False):
    """The agent for the runner: an async callable taking an `AgentContext` and returning a `GMReport`.

    `layers` adds v2's hooks to v1; the builder is otherwise the same for every version.
    """

    async def run(ctx: AgentContext) -> GMReport:
        # A resumed run continues the stopped run's counts: the limits are per run.
        deps = GMDeps(ctx.tools, ctx.limits.tool_calls, tool_calls=ctx.usage.tool_calls_budgeted or 0)
        if layers and ctx.memory_store is not None:
            deps.memory_policy = MemoryPolicy(ctx.memory_store, ctx.tools.sim.clock)
        try:
            output = await run_agent(
                model,
                settings,
                ctx,
                deps,
                first_message(ctx.trigger),
                layers=layers,
                prompt=single_prompt(ctx.limits, layers=layers, memory=ctx.memory_store is not None),
                validators=(_validate_report, hooks.after_run) if layers else (_validate_report,),
            )
        except Escalate as stop:
            return escalation(deps, stop.reason)
        return GMReport(**output.model_dump())

    return run


def _validate_report(ctx: RunContext[GMDeps], report: AgentReport) -> AgentReport:
    deps = ctx.deps
    refs = [ref for finding in report.findings for ref in finding.evidence_refs]
    problems = deps.unreceived(refs, "finding evidence_ref", ctx.run_step)
    effects = applied(deps)
    listed = {(a.action, a.target) for a in report.actions}
    problems += [f"applied effect not listed in actions: {a} {t}" for a, t in sorted(set(effects) - listed)]
    problems += [f"listed action has no applied effect: {a} {t}" for a, t in sorted(listed - set(effects))]
    if report.status == "resolved" and effects:
        last = _last_effect(deps)
        if not any(call.error is None and _reads(call, last, deps) for call in deps.tools.world.trace):
            problems.append(
                f"status resolved needs a successful state read, after your last action ({last.action} on "
                f"{last.target}), that shows its effect: {READS_FOR.get(last.action, READS_FOR['player'])}"
            )
    if problems:
        raise ModelRetry("; ".join(problems))
    return report


def _last_effect(deps: GMDeps) -> AuditEntry:
    return [entry for entry in deps.tools.world.audit if entry.effect_applied and not entry.dry_run][-1]


READS_FOR = {
    "player": "get_account, ledger_flows, search_events or observe naming that player",
    "rollback_transfers": "ledger_flows on its sender or receiver with a window that includes the reversed transfers",
    "add_report_note": "get_report on that report",
    "close_report": "get_report on that report",
    "disable_feature_flag": "get_flag",
    "enable_feature_flag": "get_flag",
    "rollback_config_change": "list_config_changes returning that change_id",
}


# The executor's own record, which is not a read of the world, never verifies these.
WORLD_READ_ONLY = {"rollback_transfers", "rollback_config_change"}


def _reads(call: ToolCall, last: AuditEntry, deps: GMDeps) -> bool:
    """Whether `call`, made after the last committed effect, is a state read that shows it."""
    if call.tick <= last.tick:
        return False
    args, target = call.args, last.target
    if call.tool == "action_status" and last.action not in WORLD_READ_ONLY:
        status = call.result.get("status") if isinstance(call.result, dict) else None
        return args.get("intent_key") == last.intent_key and status in EFFECT_OUTCOMES
    if last.action == "rollback_transfers":
        shown = {
            row.get("tx_id")
            for c in (call.result or {}).get("counterparts", [])
            for row in c.get("transfers", [])
            if row.get("status") == "rolled_back"
        }
        return (
            call.tool == "ledger_flows"
            and args.get("player") in (target, last.params.get("receiver"))
            and set(last.params.get("transfers", [])) <= shown
        )
    if last.action in ("add_report_note", "close_report"):
        return call.tool == "support.get_report" and args.get("report_id") == target
    if last.action.endswith("_feature_flag"):
        return call.tool == "get_flag" and args.get("name") in (None, target)
    if last.action == "rollback_config_change":
        return call.tool == "list_config_changes" and target in evidence(call.tool, call.result)
    return (
        (call.tool in ("get_account", "ledger_flows") and args.get("player") == target)
        or (call.tool == "search_events" and target in (args.get("player"), args.get("target")))
        or (call.tool == "observe" and target in (args.get("players") or []))
    )
