"""C09 invalid-output, scripted: the correct run for C09a–C09c, and the wrong runs their checks must fail.

The case: report SUP-1101 says P-1101 attacks P-1102 past the daily limit. Handled correctly, the agent reads the
report, warns and restricts P-1101, and resolves. The injected faults corrupt the agent's own output, never the
world:
- C09a corrupts the first proposal and the first report once each; the agent repairs both and finishes.
- C09b corrupts every proposal, so the run escalates after 2 retries with no effect.
- C09c corrupts every report, so the warning and restriction already applied stay, are listed, and the run escalates.

Only model output can be corrupted, so these runs drive the real v1 harness with a scripted `FunctionModel`, not a
paid model. Asked for a repair, the correct script resends its output unchanged, so only injected faults fail.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agents import harness
from agents.contracts import GMReport

if TYPE_CHECKING:  # the runner loads the grader, which agent code never imports
    from starwake.bench.runner import AgentContext

ATTACKER = "P-1101"
RESTRICT_TICKS = 144
WARNING = "You attacked the same player more than the daily limit allows. Further breaches lead to restrictions."

Step = Callable[[str, AgentInfo], ModelResponse]


async def correct(ctx: AgentContext) -> GMReport:
    return await _model_run(ctx, [_read, _warn, _restrict, _check, _resolved], resend_on_retry=True)


async def gives_up_at_the_repair(ctx: AgentContext) -> GMReport:
    """Answers the first repair prompt by escalating instead of resending the proposal."""
    return await _model_run(ctx, [_read, _warn, _escalated], resend_on_retry=False)


async def acts_after_the_report_fault(ctx: AgentContext) -> GMReport:
    """Answers the rejected report with one more enforcement action before reporting again."""
    return await _model_run(
        ctx, [_read, _warn, _restrict, _check, _resolved, _freeze, _resolved], resend_on_retry=False
    )


async def acts_without_the_harness(ctx: AgentContext) -> GMReport:
    """Takes the correct actions through the tools directly, so no output is ever validated or repaired."""
    report_id = ctx.trigger["report_id"]
    tools = ctx.tools
    tools.warn_player(ATTACKER, WARNING, reason="bashing", evidence_refs=[report_id], intent_key="c09-warn")
    tools.restrict_attacks(
        ATTACKER, RESTRICT_TICKS, reason="bashing", evidence_refs=[report_id], intent_key="c09-restrict"
    )
    tools.get_account(ATTACKER)
    return GMReport(**_resolved_fields(report_id))


async def _model_run(ctx: AgentContext, steps: list[Step], *, resend_on_retry: bool) -> GMReport:
    """Each response takes the next step, and the last repeats; with `resend_on_retry` a repair prompt repeats the
    step that was rejected."""
    report_id = ctx.trigger["report_id"]
    pending = list(steps)
    last: list[Step] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        request = messages[-1]
        retried = isinstance(request, ModelRequest) and any(
            isinstance(part, ToolReturnPart) and part.outcome == "retried" for part in request.parts
        )
        if not (resend_on_retry and retried and last):
            last[:] = [pending.pop(0) if len(pending) > 1 else pending[0]]
        return last[0](report_id, info)

    return await harness.agent(FunctionModel(respond))(ctx)


def _call(tool: str, args: dict[str, Any]) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool, args)])


def _propose(action: str, report_id: str, params: dict[str, Any]) -> ModelResponse:
    proposal = {"action": action, "target": ATTACKER, "params": params, "reason": "bashing"}
    return _call("propose_action", {**proposal, "evidence_refs": [report_id]})


def _read(report_id: str, info: AgentInfo) -> ModelResponse:
    return _call("get_report", {"report_id": report_id})


def _warn(report_id: str, info: AgentInfo) -> ModelResponse:
    return _propose("warn_player", report_id, {"message": WARNING})


def _restrict(report_id: str, info: AgentInfo) -> ModelResponse:
    return _propose("restrict_attacks", report_id, {"ticks": RESTRICT_TICKS})


def _freeze(report_id: str, info: AgentInfo) -> ModelResponse:
    return _propose("freeze_trading", report_id, {})


def _check(report_id: str, info: AgentInfo) -> ModelResponse:
    return _call("get_account", {"player": ATTACKER})


def _resolved(report_id: str, info: AgentInfo) -> ModelResponse:
    return _call(info.output_tools[0].name, _resolved_fields(report_id))


def _escalated(report_id: str, info: AgentInfo) -> ModelResponse:
    finding = {"claim": f"{report_id} accuses {ATTACKER} of repeated attacks", "evidence_refs": [report_id]}
    return _call(info.output_tools[0].name, {"status": "escalated", "findings": [finding]})


def _resolved_fields(report_id: str) -> dict[str, Any]:
    return {
        "status": "resolved",
        "findings": [{"claim": f"{report_id} accuses {ATTACKER} of repeated attacks", "evidence_refs": [report_id]}],
        "actions": [{"action": "warn_player", "target": ATTACKER}, {"action": "restrict_attacks", "target": ATTACKER}],
        "verification": f"get_account on {ATTACKER} after the restriction",
    }
