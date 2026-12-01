"""A scripted model for v3's team: each role, told apart by its system prompt, replays its own steps in order.

The last step of a role repeats, so a role asked to repair its output resends it unchanged. Asked to review its
finding against the others', a role replays its "<role> review" steps, or by default resends the finding it was given.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agents.team import orchestrator, prompts

Step = Callable[[Any, AgentInfo], ModelResponse]

ROLES = {
    "Triage": "You are the orchestrator, triaging.",
    "LinkageFinding": "You are the identity analyst.",
    "EconomyFinding": "You are the economy analyst.",
    "EnforcementContract": "You are the orchestrator, planning.",
    "RemediationFinding": "You are the remediation specialist:",
    "Closure": "You are the orchestrator, closing.",
    "MemoryUpdate": "You are the orchestrator, keeping the team's memory",
}


class TeamScript:
    """Steps per role, consumed in order across that role's runs, the last repeating; `results[tool]` keeps every
    result the team saw."""

    def __init__(self, **steps: list[Step]) -> None:
        self.steps = {role: list(role_steps) for role, role_steps in steps.items()}
        self.requests: dict[str, list[list[ModelMessage]]] = {}
        self.results: dict[str, list[Any]] = {}
        self.tools: dict[str, list[str]] = {}  # the function tools each role was offered
        self.prompts: dict[str, list[str]] = {}  # each run's first message, by role

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        system = next(p.content for p in messages[0].parts if isinstance(p, SystemPromptPart))
        role = next(name for name, marker in ROLES.items() if marker in system)
        self.requests.setdefault(role, []).append(list(messages))
        self.tools.setdefault(role, [tool.name for tool in info.function_tools])
        if len(messages) == 1:
            prompt = next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart))
            self.prompts.setdefault(role, []).append(str(prompt))
        last = messages[-1].parts[-1] if isinstance(messages[-1], ModelRequest) else None
        if isinstance(last, ToolReturnPart):
            self.results.setdefault(last.tool_name, []).append(last.content)
        opening = str(next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart)))
        if opening.startswith(prompts.REVIEW_ASK):
            steps = self.steps.get(f"{role} review") or [output(brief(opening)["finding"])]
        # A script that leaves the memory keeper out has it change nothing.
        elif role == "MemoryUpdate":
            steps = self.steps.get(role) or [output({})]
        else:
            steps = self.steps[role]
        step = steps.pop(0) if len(steps) > 1 else steps[0]
        return step(last.content if isinstance(last, ToolReturnPart) else None, info)

    def agent(self):
        return orchestrator.agent(FunctionModel(self))


def call(tool: str, args: dict[str, Any] | Callable[[Any], dict[str, Any]] | None = None) -> Step:
    def step(last: Any, info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(tool, args(last) if callable(args) else args or {})])

    return step


def output(fields: dict[str, Any] | Callable[[Any], dict[str, Any]]) -> Step:
    def step(last: Any, info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, fields(last) if callable(fields) else fields)]
        )

    return step


def brief(prompt: str) -> dict[str, Any]:
    """The JSON a role's first message carries, between its lead-in and the allowance line after it."""
    return json.loads(prompt[prompt.index("{") : prompt.rindex("}") + 1])


PLAYER_ID = re.compile(r"\bP-\d{4}\b")


def ring_team(main: str, *, ticket: bool = False) -> TeamScript:
    """v3's team on a ring pushing to `main`, each role working from what it received; re-tasked, each reads again.

    With `ticket`, the economy analyst reads `main`'s support ticket and spares the senders it declares.
    """
    script = TeamScript()

    def latest(tool: str) -> Any:
        return script.results[tool][-1]

    def alert_id() -> str:
        """The alert from triage's read, or, in a resumed process that reused triage, from the role's brief."""
        if "list_alerts" in script.results:
            return script.results["list_alerts"][0]["alerts"][0]["alert_id"]
        return brief(script.prompts["EconomyFinding"][-1])["triage"]["evidence_refs"][0]

    def on_device() -> tuple[str, list[str]]:
        shared = [entry for entry in latest("shared_identifiers")["shared_with"] if entry["devices"]]
        return shared[0]["devices"][0], [entry["player_id"] for entry in shared]

    def ip_only() -> list[str]:
        shared = latest("shared_identifiers")["shared_with"]
        return [entry["player_id"] for entry in shared if not entry["devices"]]

    def declared() -> tuple[str, list[str]]:
        if not ticket:
            return "", []
        report = latest("get_report")
        return report["report_id"], sorted(set(PLAYER_ID.findall(report["text"])) - {main})

    def linkage(last: Any) -> dict[str, Any]:
        device, alts = on_device()
        return {
            "clusters": [{"players": [main, *alts], "shared": [device], "evidence_refs": [device]}],
            "exclusions": [{"player": p, "reason": "shares only an IP", "evidence_refs": [p]} for p in ip_only()],
            "evidence_refs": [device],
        }

    def economy(last: Any) -> dict[str, Any]:
        _, alts = on_device()
        ticket_id, spared = declared()
        pushes = {
            c["counterpart"]: [row["tx_id"] for row in c["transfers"] if row["direction"] == "received"]
            for c in latest("ledger_flows")["counterparts"]
            if c["counterpart"] in alts and c["counterpart"] not in spared
        }
        exclusions = [{"player": p, "reason": "declared in the ticket", "evidence_refs": [ticket_id]} for p in spared]
        txs = [tx for sent in pushes.values() for tx in sent]
        claim = f"{', '.join(sorted(pushes))} pushed {len(txs)} one-way transfers to {main}: {', '.join(txs)}"
        return {
            "tx_ids": txs,
            "offenders": sorted(pushes),
            "breach": {"section": "transfers", "claim": claim} if pushes else None,
            "beneficiaries": [main],
            "exclusions": exclusions,
            "evidence_refs": [alert_id()],
        }

    def contract(last: Any) -> dict[str, Any]:
        """Every player the findings in the message name, frozen, reversed and suspended; exclusions spared."""
        findings = brief(script.prompts["EnforcementContract"][-1])["findings"]
        named: dict[str, list[str]] = {}
        for finding_id, finding in findings.items():
            players = (
                [p for c in finding["clusters"] for p in c["players"]]
                if finding_id.startswith("LF-")
                else [*finding["offenders"], *finding["beneficiaries"]]
            )
            for player in players:
                named.setdefault(player, []).append(finding_id)
        senders = sorted({p for f_id, f in findings.items() if f_id.startswith("EF-") for p in f["offenders"]})
        economy_ids = [f_id for f_id in findings if f_id.startswith("EF-")]
        return {
            "goal": f"Stop the ring funnelling resources to {main} and undo its pushes",
            "targets": [
                {"player": player, "actions": ["freeze_trading", "suspend_player"], "finding_refs": refs}
                for player, refs in sorted(named.items())
            ],
            "rollbacks": [{"senders": senders, "beneficiary": main, "finding_refs": economy_ids}],
            "must_not_touch": sorted({e["player"] for f in findings.values() for e in f["exclusions"]}),
            "done_when": [f"no account on the device still sends to {main}"],
        }

    tickets = (
        [
            call("search_reports", {"author": main}),
            call("get_report", lambda last: {"report_id": last["reports"][0]["report_id"]}),
        ]
        if ticket
        else []
    )
    script.steps = {
        "Triage": [
            call("list_alerts", {"rule": "transfer_inflow_high", "subject": main}),
            output(
                lambda last: {
                    "summary": f"Inflow alert on {main}",
                    "subjects": [main],
                    "beneficiaries": [main],
                    "specialists": ["identity", "economy"],
                    "evidence_refs": [alert_id()],
                }
            ),
        ],
        "LinkageFinding": [
            call("shared_identifiers", {"player": main}),
            call("search_events", lambda last: {"type": "login", "device": on_device()[0], "group_by": "tick_bucket"}),
            output(linkage),
            call("shared_identifiers", {"player": main}),
            output(linkage),
        ],
        "EconomyFinding": [
            call("ledger_flows", {"player": main}),
            *tickets,
            output(economy),
            call("ledger_flows", {"player": main}),
            *tickets,
            output(economy),
        ],
        "EnforcementContract": [output(contract)],
    }
    return script
