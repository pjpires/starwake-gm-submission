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
from agents.storage.checkpoint import CONFIRMED, NOT_DISPATCHED, PENDING, UNCONFIRMED, CheckpointStore, StoredIntent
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
ATTEMPTS = 2  # the first failed verification re-tasks investigation; the second ends escalated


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
            if self.checkpoint.get("tiers") is None:
                self.checkpoint.put("tiers", self.team.call("get_roles").get("tiers", []))
            elif self.team.ctx.resumed and (unsettled := self._reconcile()):
                return self._unreconciled(unsettled)
            return await self._phases()
        except Escalate as stop:
            report = self._escalation(stop.reason)
            self.checkpoint.finish("report", report.model_dump(mode="json"), self._tick())
            return report

    def _reconcile(self) -> list[StoredIntent]:
        """After downtime: re-check the role's tiers, and settle each intent the stopped run never confirmed.

        Returns the intents still unsettled: neither confirmed nor known never dispatched, even after a retried lookup.
        """
        before = self.checkpoint.get("tiers")
        now = self.team.call("get_roles").get("tiers", [])
        self.checkpoint.put("tiers", now)
        settled, unsettled = {}, []
        for intent in self.checkpoint.intents(PENDING, UNCONFIRMED):
            status = self.team.call("action_status", intent.key)
            if "error" in status:
                status = self.team.call("action_status", intent.key)
            if status.get("status") in DISPATCHED:
                self.checkpoint.settle(intent.key, CONFIRMED, status.get("result"))
            elif status.get("status") == "unknown_key":
                self.checkpoint.settle(intent.key, NOT_DISPATCHED, None)
            else:
                unsettled.append(intent)
            settled[intent.key] = status.get("status") or status.get("error")
        revoked = sorted(set(before) - set(now))
        self._event("reconcile", 1, {"tiers": now, "revoked": revoked, "intents": settled})
        return unsettled

    def _unreconciled(self, unsettled: list[StoredIntent]) -> GMReport:
        """Escalates rather than enforce on top of intents whose outcome is unknown: one might land twice."""
        report = GMReport(
            status="escalated",
            findings=[
                Finding(
                    claim=f"Resume could not settle intent {i.key} ({i.action} on {i.target}): action_status did "
                    "not say whether it was dispatched, so it was not dispatched again",
                    evidence_refs=[i.key],
                )
                for i in unsettled
            ],
            actions=self._actions(),
            unavailable_sources=self._unavailable(),
        )
        self.checkpoint.finish("report", report.model_dump(mode="json"), self._tick())
        self._event("report", 1, report.model_dump(mode="json"))
        return report

    async def _phases(self) -> GMReport:
        triage = Triage(**await self._phase("triage", 1, self._triage))
        findings: dict[str, Any] = {}
        contracts: list[EnforcementContract] = []
        verdict: Verdict = {"passed": True, "problems": []}
        since: int | None = None  # the tick enforcement began, from which inflows count as continuing
        for attempt in range(1, ATTEMPTS + 1):
            # A failed verification re-tasks investigation once, with the verifier's reason.
            hint = verdict["problems"] if attempt > 1 else []
            findings.update(
                await self._phase("investigate", attempt, self._investigate, triage, attempt, hint, findings)
            )
            contract = EnforcementContract(
                **await self._phase("plan", attempt, self._plan, triage, findings, contracts, hint)
            )
            if not _enforces(contract):
                break
            contracts.append(contract)
            enforced = await self._phase("enforce", attempt, self._enforce, contract, findings)
            since = enforced["start_tick"] if since is None else since
            verdict = await self._phase(
                "verify", attempt, self._verify, triage, contracts, enforced["done"], since, verdict
            )
            if verdict["passed"] or not verdict["retask"] or contract.status == "escalate":
                break
        closed = None
        # After a failed verification, a retry plan that does not enforce leaves the run escalated.
        if contract.status == "closed_unfounded" and verdict["passed"]:
            closed = Closure(**await self._phase("close", 1, self._close, findings)).closed
        return self._finish(contract, findings, verdict, closed)

    def _finish(
        self, contract: EnforcementContract, findings: dict[str, Any], verdict: dict[str, Any], closed: bool | None
    ) -> GMReport:
        # A re-tasked investigation's findings replace the earlier ones in the report.
        last = max((int(finding_id.rsplit("-", 1)[1]) for finding_id in findings), default=1)
        report = self._report(contract, {k: v for k, v in findings.items() if k.endswith(f"-{last}")}, verdict, closed)
        self.checkpoint.finish("report", report.model_dump(mode="json"), self._tick())
        self._event("report", 1, report.model_dump(mode="json"))
        return report

    async def _phase(self, phase: str, attempt: int, work: Callable[..., Awaitable[Any]], *args: Any) -> dict[str, Any]:
        """A finished phase's stored result, or `work(*args)` run now and checkpointed."""
        stored = self.checkpoint.finished(phase, attempt)
        if stored is not None:
            self._event(phase, attempt, stored, reused=True)
            return stored
        result = await work(*args)
        result = result.model_dump(mode="json") if isinstance(result, BaseModel) else result
        self.checkpoint.finish(phase, result, self._tick(), attempt)
        self._event(phase, attempt, result)
        return result

    def _event(self, phase: str, attempt: int, result: dict[str, Any], reused: bool = False) -> None:
        event = {"phase": phase, "attempt": attempt, "tick": self._tick(), "result": result}
        self.team.ctx.events.append({**event, "reused": True} if reused else event)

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

    async def _investigate(
        self, triage: Triage, attempt: int, hint: list[str], earlier: dict[str, Any]
    ) -> dict[str, Any]:
        case = {"trigger": self.team.ctx.trigger, "triage": triage.model_dump()}
        if hint:
            case |= {"verifier": hint, "earlier_findings": earlier}
        brief = json.dumps(case, sort_keys=True)
        ask = "The verifier found a problem after enforcement; investigate it" if hint else "Investigate this case"
        findings: dict[str, Any] = {}
        if "identity" in triage.specialists:
            linkage = await self.team.ask(roles.IDENTITY, f"{ask}:\n{brief}")
            findings[f"LF-{attempt}"] = linkage.model_dump(mode="json")
        if "economy" in triage.specialists:
            # The identity analyst's linkage is handed on, so the economy analyst knows whose transfers to weigh.
            handed = {**case, "linkage": findings[f"LF-{attempt}"]} if f"LF-{attempt}" in findings else case
            economy = await self.team.ask(roles.ECONOMY, f"{ask}:\n{json.dumps(handed, sort_keys=True)}")
            findings[f"EF-{attempt}"] = economy.model_dump(mode="json")
        if "remediation" in triage.specialists:
            remediation = await self.team.ask(roles.REMEDIATION, f"{ask}:\n{brief}")
            findings[f"RF-{attempt}"] = remediation.model_dump(mode="json")
        return findings

    async def _plan(
        self, triage: Triage, findings: dict[str, Any], earlier: list[EnforcementContract], hint: list[str]
    ) -> EnforcementContract:
        role = Role(
            "EnforcementContract",
            prompts.PLAN_PROMPT,
            EnforcementContract,
            ("get_rule",),
            check=_plan_check(findings, self.team.ctx.trigger),
            share=0.05,
        )
        case: dict[str, Any] = {
            "triage": triage.model_dump(),
            "findings": findings,
            "unavailable_sources": self._unavailable(),
        }
        if hint:
            case |= {"verifier": hint, "executed_contracts": [c.model_dump() for c in earlier]}
        return await self.team.ask(role, f"Plan the enforcement:\n{json.dumps(case, sort_keys=True)}")

    async def _enforce(self, contract: EnforcementContract, findings: dict[str, Any]) -> dict[str, Any]:
        if problems := contract_validator.problems(contract, findings):
            raise InvalidContract("; ".join(problems))
        # Kept across a resume, so inflows during downtime still count as continuing.
        attempt = len([phase for phase, _ in self.checkpoint.phases() if phase == "enforce"]) + 1
        start = self.checkpoint.get(f"enforce_start:{attempt}")
        if start is None:
            start = self._tick()
            self.checkpoint.put(f"enforce_start:{attempt}", start)
        transfer_refs = {ref: finding.get("tx_ids", []) for ref, finding in findings.items()}
        return {
            "start_tick": start,
            "done": enforcer.execute(self.team, contract, _finding_refs(findings), transfer_refs=transfer_refs),
        }

    async def _verify(
        self,
        triage: Triage,
        contracts: list[EnforcementContract],
        done: list[Dispatch],
        since: int,
        earlier: Verdict,
    ) -> Verdict:
        trigger = self.team.ctx.trigger
        beneficiaries = {*triage.beneficiaries, *(s.beneficiary for c in contracts for s in c.rollbacks)}
        if trigger.get("type") == "alert" and trigger.get("rule", "").startswith("transfer_inflow"):
            beneficiaries.add(trigger["subject"])
        return verifier.verify(self.team, contracts, done, sorted(beneficiaries), since, earlier)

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
        if contract.status == "act" or not verdict["passed"]:
            status = "resolved" if verdict["passed"] else "escalated"
        elif contract.status == "escalate" or (contract.status == "closed_unfounded" and not closed):
            status = "escalated"
        else:
            status = contract.status
        verification = (
            "State read after enforcement shows every committed effect, and no unexplained inflow continues."
            if verdict["passed"]
            else "Verification failed: " + "; ".join(verdict["problems"])
        )
        return GMReport(
            status=status,
            findings=_report_findings(findings),
            actions=self._actions(),
            unavailable_sources=self._unavailable(),
            verification=verification if _enforces(contract) or not verdict["passed"] else "",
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
        elif finding_id.startswith("RF-"):
            ids += [finding["change_id"]] if finding["change_id"] else []
        else:
            ids += finding["tx_ids"]
        refs[finding_id] = sorted(set(ids))
    return refs


def _enforces(contract: EnforcementContract) -> bool:
    return contract.status == "act" or (contract.status == "escalate" and bool(contract.targets))


def _report_findings(findings: dict[str, Any]) -> list[Finding]:
    out = []
    for finding_id, finding in findings.items():
        if finding_id.startswith("RF-"):
            if finding["change_id"]:
                claim = f"{finding['change_id']} set {finding['parameter']}, the defect behind flag {finding['flag']}"
                if finding["unrelated"]:
                    claim += f"; {', '.join(finding['unrelated'])} do not touch it"
                out.append(Finding(claim=claim, evidence_refs=[*finding["evidence_refs"], finding["change_id"]]))
            continue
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
