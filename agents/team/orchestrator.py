"""v3: v2 plus the team. A Python state machine runs the phases; models only fill typed contracts.

    triage -> investigate -> plan -> enforce -> verify -> report

The orchestrator model returns `Triage` and `EnforcementContract`; the identity and economy specialists return
`LinkageFinding` and `EconomyFinding` over read-only tools. Every model role runs through the builder with
the v2 layers on. The enforcer and the verifier are code. Each finished phase is checkpointed in `state.db`, so a
resumed run continues from the first unfinished phase with the stored results.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from agents import builder
from agents.builder import Escalate, GMDeps, Role
from agents.context import AgentContext
from agents.contracts import Finding, GMReport, ReportedAction
from agents.gatekeeper import withheld
from agents.storage.checkpoint import CheckpointStore
from agents.team import contract_validator, enforcer, prompts, roles, verifier
from agents.team.contracts import (
    Closure,
    Dispatch,
    EnforcementContract,
    Triage,
    Verdict,
)
from agents.team.team import Team
from starwake.ops.executor import DISPATCHED

DONE = (*DISPATCHED, "already_applied")

PHASES = ("triage", "investigate", "plan", "enforce", "verify", "report")


class InvalidContract(Exception):
    """A contract reached enforcement without passing the validator."""


def agent(model: Model, settings: ModelSettings | None = None):
    """v3 for the runner: an async callable taking an `AgentContext` and returning a `GMReport`."""

    async def run(ctx: AgentContext) -> GMReport:
        return await Orchestrator(Team(model, settings, ctx, CheckpointStore(ctx.checkpoint or ":memory:"))).run()

    return run


class Orchestrator:
    def __init__(self, team: Team) -> None:
        self.team = team
        self.checkpoint = team.checkpoint

    async def run(self) -> GMReport:
        try:
            return await self._phases()
        except Escalate as stop:
            report = self._escalation(stop.reason)
            self.checkpoint.finish("report", report.model_dump(mode="json"), self._tick())
            return report

    async def _phases(self) -> GMReport:
        triage = Triage(**await self._phase("triage", 1, self._triage))
        attempt = 1
        findings = await self._phase("investigate", attempt, lambda: self._investigate(triage, attempt))
        contract = EnforcementContract(**await self._phase("plan", attempt, lambda: self._plan(triage, findings)))
        done: list[Dispatch] = []
        verdict: Verdict = {"passed": True, "problems": []}
        if _enforces(contract):
            done = (await self._phase("enforce", attempt, lambda: self._enforce(contract, findings)))["done"]
            verdict = await self._phase("verify", attempt, lambda: self._verify(contract, done))
        closed = None
        if contract.status == "closed_unfounded":
            closed = Closure(**await self._phase("close", 1, lambda: self._close(findings))).closed
        report = self._report(contract, findings, verdict, closed)
        self.checkpoint.finish("report", report.model_dump(mode="json"), self._tick())
        return report

    async def _phase(self, phase: str, attempt: int, work: Callable[[], Awaitable[Any]]) -> dict[str, Any]:
        """A finished phase's stored result, or the phase run now and checkpointed."""
        stored = self.checkpoint.finished(phase, attempt)
        if stored is not None:
            return stored
        result = await work()
        result = result.model_dump(mode="json") if isinstance(result, BaseModel) else result
        self.checkpoint.finish(phase, result, self._tick(), attempt)
        return result

    # Phases ------------------------------------------------------------------------------------------

    async def _triage(self) -> Triage:
        role = Role(
            "Triage",
            prompts.TRIAGE_PROMPT,
            Triage,
            ("get_alert", "list_alerts", "get_rule"),
            support=True,
            share=0.1,
            check=roles.received_check(lambda t: [*t.subjects, *t.beneficiaries, *t.evidence_refs]),
        )
        return await self.team.ask(role, builder.first_message(self.team.ctx.trigger))

    async def _investigate(self, triage: Triage, attempt: int) -> dict[str, Any]:
        case = {"trigger": self.team.ctx.trigger, "triage": triage.model_dump()}
        brief = json.dumps(case, sort_keys=True)
        findings: dict[str, Any] = {}
        if "identity" in triage.specialists:
            linkage = await self.team.ask(roles.IDENTITY, f"Investigate this case:\n{brief}")
            findings[f"LF-{attempt}"] = linkage.model_dump(mode="json")
        if "economy" in triage.specialists:
            handed = {**case, "linkage": findings[f"LF-{attempt}"]} if f"LF-{attempt}" in findings else case
            economy = await self.team.ask(
                roles.ECONOMY, f"Investigate this case:\n{json.dumps(handed, sort_keys=True)}"
            )
            findings[f"EF-{attempt}"] = economy.model_dump(mode="json")
        return findings

    async def _plan(self, triage: Triage, findings: dict[str, Any]) -> EnforcementContract:
        role = Role(
            "EnforcementContract",
            prompts.PLAN_PROMPT,
            EnforcementContract,
            ("get_rule",),
            check=_plan_check(findings, self.team.ctx.trigger),
            share=0.05,
        )
        message = json.dumps(
            {"triage": triage.model_dump(), "findings": findings, "unavailable_sources": self._unavailable()},
            sort_keys=True,
        )
        return await self.team.ask(role, f"Plan the enforcement:\n{message}")

    async def _enforce(self, contract: EnforcementContract, findings: dict[str, Any]) -> dict[str, list[Dispatch]]:
        if problems := contract_validator.problems(contract, findings):
            raise InvalidContract("; ".join(problems))
        transfer_refs = {ref: finding.get("tx_ids", []) for ref, finding in findings.items()}
        return {"done": enforcer.execute(self.team, contract, _finding_refs(findings), transfer_refs=transfer_refs)}

    async def _verify(self, contract: EnforcementContract, done: list[Dispatch]) -> Verdict:
        return verifier.verify(self.team, contract, done)

    async def _close(self, findings: dict[str, Any]) -> Closure:
        report_id = self.team.ctx.trigger["report_id"]
        role = Role(
            "Closure",
            prompts.CLOSE_PROMPT,
            Closure,
            ("get_rule",),
            support=True,
            writes=("close_report",),
            share=0.1,
            close_report_id=report_id,
            check=_closure_check(report_id),
        )
        brief = json.dumps({"report_id": report_id, "findings": findings}, sort_keys=True)
        return await self.team.ask(role, f"Close this report as unfounded:\n{brief}")

    # Report ------------------------------------------------------------------------------------------

    def _report(
        self, contract: EnforcementContract, findings: dict[str, Any], verdict: Verdict, closed: bool | None
    ) -> GMReport:
        if contract.status == "act":
            status = "resolved" if verdict["passed"] else "escalated"
        elif contract.status == "escalate" or (contract.status == "closed_unfounded" and not closed):
            status = "escalated"
        else:
            status = contract.status
        verification = (
            "State read after enforcement shows every committed effect."
            if verdict["passed"]
            else "Verification failed: " + "; ".join(verdict["problems"])
        )
        return GMReport(
            status=status,
            findings=_report_findings(findings),
            actions=self._actions(),
            unavailable_sources=self._unavailable(),
            verification=verification if _enforces(contract) else "",
        )

    def _escalation(self, reason: builder.EscalationReason) -> GMReport:
        return builder.escalation(GMDeps(self.team.ctx.tools, self.team.ctx.limits.tool_calls), reason)

    def _actions(self) -> list[ReportedAction]:
        deps = GMDeps(self.team.ctx.tools, self.team.ctx.limits.tool_calls)
        return [ReportedAction(action=action, target=target) for action, target in builder.applied(deps)]

    def _unavailable(self) -> list[str]:
        world = self.team.ctx.tools.world
        return sorted({call.tool for call in world.trace if call.error is not None} | withheld(world))

    def _tick(self) -> int:
        return self.team.ctx.tools.world.tick


def _plan_check(
    findings: dict[str, Any], trigger: dict[str, Any]
) -> Callable[[GMDeps, EnforcementContract, int], list[str]]:
    def check(deps: GMDeps, contract: EnforcementContract, step: int) -> list[str]:
        players = [t.player for t in contract.targets] + [
            p for s in contract.rollbacks for p in (*s.senders, s.beneficiary)
        ]
        problems = [
            *deps.unreceived([*players, *contract.must_not_touch], "player", step),
            *contract_validator.problems(contract, findings),
        ]
        if contract.status == "closed_unfounded" and (trigger.get("type") != "report" or not trigger.get("report_id")):
            problems.append("closed_unfounded requires the trigger to be a player report")
        return problems

    return check


def _closure_check(report_id: str) -> Callable[[GMDeps, Closure, int], list[str]]:
    def check(deps: GMDeps, closure: Closure, step: int) -> list[str]:
        if closure.report_id != report_id:
            return [f"the report to close is the trigger's, {report_id}"]
        closes = [
            call
            for call in deps.tools.world.trace
            if call.tool == "support.close_report" and call.args.get("report_id") == report_id
        ]
        if closure.closed and not any(isinstance(c.result, dict) and c.result.get("status") in DONE for c in closes):
            return [f"{report_id} is not closed: call close_report before returning closed true"]
        return []

    return check


def _finding_refs(findings: dict[str, Any]) -> dict[str, list[str]]:
    """Each finding's evidence ids, its own and its parts', for the enforcer to cite."""
    refs: dict[str, list[str]] = {}
    for finding_id, finding in findings.items():
        ids = list(finding["evidence_refs"])
        if finding_id.startswith("LF-"):
            ids += [ref for cluster in finding["clusters"] for ref in cluster["evidence_refs"]]
        else:
            ids += finding["tx_ids"]
        refs[finding_id] = sorted(set(ids))
    return refs


def _enforces(contract: EnforcementContract) -> bool:
    return contract.status == "act" or (contract.status == "escalate" and bool(contract.targets))


def _report_findings(findings: dict[str, Any]) -> list[Finding]:
    out = []
    for finding_id, finding in findings.items():
        if finding_id.startswith("LF-"):
            for cluster in finding["clusters"]:
                claim = (
                    f"{', '.join(cluster['players'])} are one person's accounts, sharing {', '.join(cluster['shared'])}"
                )
                out.append(Finding(claim=claim, evidence_refs=cluster["evidence_refs"]))
        elif finding["offenders"]:
            claim = f"{', '.join(finding['offenders'])} broke the rules"
            # Offenders include mission-only players, so who sent which transfer is not claimed.
            if finding["beneficiaries"]:
                claim += f"; {', '.join(finding['beneficiaries'])} received the rule-breaking transfers"
            if finding["victims"]:
                claim += f"; {', '.join(finding['victims'])} lost by the breach"
            out.append(Finding(claim=claim, evidence_refs=[*finding["evidence_refs"], *finding["tx_ids"]]))
        for exclusion in finding["exclusions"]:
            claim = f"{exclusion['player']} is not part of the breach: {exclusion['reason']}"
            out.append(Finding(claim=claim, evidence_refs=exclusion["evidence_refs"]))
    return out
