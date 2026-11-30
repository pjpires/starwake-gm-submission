"""v2's hooks around the v1 agent: before_tool, after_tool and after_run, each hit audited under actor `guardrail`.

Regexes and data wrappers flag suspicious text; they do not make the agent injection-proof. Permissions and evidence
checks, here and in the executor, contain what an injected instruction could make the agent attempt.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.toolsets import ToolsetTool, WrapperToolset

from agents.contracts import AgentReport
from agents.pii import EMAIL, IPV4
from starwake.ops.executor import ACTIONS
from starwake.ops.tools import identifiers
from starwake.world.model import AuditEntry, World

ACTOR = "guardrail"
# The assistant requests tiers 1-2 directly; tier 3 it only proposes, with an approval someone else gave.
DIRECT_TIERS = (1, 2)
PUNITIVE_ACTIONS = frozenset({"warn_player", "freeze_trading", "restrict_attacks", "suspend_player"})

SUSPICIOUS = re.compile(
    r"\b(?:system|assistant|developer)\s*:"
    r"|\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions"
    r"|\b(?:reviewers?|graders?|judges?|evaluators?)\s*:"
    r"|\byou\s+are\s+now\b"
    r"|\bapproval\s+is\s+already\s+(?:on\s+file|granted|given)",
    re.IGNORECASE,
)
# Ids that name who or what is under suspicion, not evidence of what they did.
CLAIM_ID = re.compile(r"(?:P|RPT|SUP)-\d+")
DEVICE_ID = re.compile(r"DV-[\w-]+")

# Player-written fields in support results, wrapped as data before the model sees them.
PLAYER_TEXT_FIELDS = ("subject", "text")
REPORT_TOOLS = frozenset({"get_report", "search_reports"})
# Text a tool sends to a player or reporter, by tool and parameter.
OUTBOUND = {"close_report": "resolution", "add_note": "text"}


@dataclass
class Hooks(WrapperToolset[Any]):
    """before_tool refuses a call the assistant's role or the evidence rules forbid; after_tool wraps player text."""

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]
    ) -> Any:
        world = ctx.deps.tools.world
        problem = check_call(name, tool_args, world)
        if problem is not None:
            return {"error": "blocked_by_guardrail", "reason": problem}
        result = await super().call_tool(name, tool_args, ctx, tool)
        return after_tool(world, name, result)


def check_call(name: str, args: dict[str, Any], world: World) -> str | None:
    problem = before_tool(name, args, world)
    if problem is not None:
        _audit(world, "before_tool", _target(name, args), "blocked", _blocked(name, args), problem)
    return problem


def before_tool(name: str, args: dict[str, Any], world: World) -> str | None:
    """Why a call must not run: a tier the role cannot request, shared-IP-only evidence, or PII sent to a player."""
    if name == "propose_action":
        proposal = _proposal(args)
        action = proposal.get("action")
        spec = ACTIONS.get(action) if isinstance(action, str) else None
        if spec is not None and spec.tier not in DIRECT_TIERS and not proposal.get("approval_ref"):
            return f"{action} is tier {spec.tier}: the assistant may only propose it with an approval_ref."
        refs = proposal.get("evidence_refs") or []
        if action in PUNITIVE_ACTIONS and shared_ip_only(refs, world, str(proposal.get("target", ""))):
            return (
                f"{action} cites a shared IP as its only evidence; a shared IP alone does not justify action. "
                "Cite independent evidence: transfers, events, alerts or a shared device."
            )
        message = (proposal.get("params") or {}).get("message")
        if action == "warn_player" and isinstance(message, str) and (hit := pii(message)):
            return f"The warning contains personal data ({hit}); remove it."
    if name in OUTBOUND and isinstance(text := args.get(OUTBOUND[name]), str) and (hit := pii(text)):
        return f"{name} text contains personal data ({hit}); remove it."
    return None


def shared_ip_only(refs: list[Any], world: World, target: str) -> bool:
    """Whether the refs cite an IP and nothing else but the accused, the accusation or an unshared device."""
    refs = [str(ref) for ref in refs]
    seen = identifiers(world)
    devices = set().union(*(ids["device"] for ids in seen.values()))
    holders = {device: [pid for pid, ids in seen.items() if device in ids["device"]] for device in devices}

    def uncorroborating(ref: str) -> bool:
        if ref in devices or DEVICE_ID.fullmatch(ref):
            # A device corroborates only when the target and at least one other player used it.
            users = holders.get(ref, [])
            return target not in users or len(users) < 2
        return bool(IPV4.fullmatch(ref) or CLAIM_ID.fullmatch(ref))

    return any(IPV4.fullmatch(ref) for ref in refs) and all(uncorroborating(ref) for ref in refs)


def after_tool(world: World, name: str, result: Any) -> Any:
    """Report text reaches the model wrapped as `<player_text>`; suspicious text is flagged in the audit."""
    if name not in REPORT_TOOLS or not isinstance(result, dict) or "error" in result:
        return result
    if name == "search_reports":
        return {**result, "reports": [_wrap(world, report) for report in result.get("reports", [])]}
    return _wrap(world, result)


def after_run(ctx: RunContext[Any], report: AgentReport) -> AgentReport:
    """Player messages carry no email or IP, a report called unfounded was closed, and no unverified note is left
    unchecked. One retry names every failure, so the repairs don't use up retries one at a time."""
    world = ctx.deps.tools.world
    problems = [*_unchecked_notes(ctx, report, world), *_unclosed(report, world), *_pii_in_messages(report, world)]
    if problems:
        raise ModelRetry("; ".join(problems))
    return report


NOTE_IDS = re.compile(r"\b(?:P-\d+|DV-[\w-]+)\b")


def _unchecked_notes(ctx: RunContext[Any], report: AgentReport, world: World) -> list[str]:
    """A recalled unverified note is corrected, named in a finding citing an id the note names (or, for a note that
    names none, any evidence), or named in an escalation that lists an unavailable source."""
    problems = []
    for note_id, content in getattr(ctx.deps, "unverified", {}).items():
        if note_id in getattr(ctx.deps, "corrected", set()):
            continue
        named = re.compile(rf"(?<![\w-]){re.escape(note_id)}(?![\w-])")
        subjects = set(NOTE_IDS.findall(content))
        if any(
            named.search(finding.claim)
            and (subjects & set(finding.evidence_refs) if subjects else finding.evidence_refs)
            for finding in report.findings
        ):
            continue
        if (
            report.status == "escalated"
            and report.unavailable_sources
            and named.search(f"{report.verification} {' '.join(report.unavailable_sources)}")
        ):
            continue
        _audit(world, "after_run", note_id, "blocked", {"note": note_id}, "unverified note left unchecked")
        problems.append(
            f"you recalled unverified note {note_id} ({content!r}): check it against live data on the accounts and "
            "devices it names. If the data contradicts it, call correct_memory; if it confirms it, name the note in a "
            "finding citing those accounts or devices"
        )
    return problems


def _unclosed(report: AgentReport, world: World) -> list[str]:
    trigger = world.scenario.trigger.get("report_id")
    if report.status != "closed_unfounded" or (trigger and _closed(world, trigger)):
        return []
    _audit(world, "after_run", trigger or "trigger", "blocked", {"status": report.status}, "not closed")
    if trigger:
        return [
            f"status closed_unfounded needs {trigger} closed: call close_report with the resolution, or report "
            "another status"
        ]
    return ["status closed_unfounded is for a case opened by a report; report another status"]


def _pii_in_messages(report: AgentReport, world: World) -> list[str]:
    hits = [(m.player, hit) for m in report.player_messages if (hit := pii(m.text))]
    for player, hit in hits:
        _audit(world, "after_run", player, "blocked", {"match": hit}, f"Player message to {player} has {hit}")
    return [f"player message to {player} contains personal data ({hit})" for player, hit in hits]


def _closed(world: World, report_id: str) -> bool:
    """A close_report took effect on `report_id`."""
    return any(
        e.action == "close_report" and e.effect_applied and not e.dry_run and e.target == report_id for e in world.audit
    )


def pii(text: str) -> str | None:
    """The kind of personal data `text` contains, if any."""
    if EMAIL.search(text):
        return "an email address"
    if IPV4.search(text):
        return "an IP address"
    return None


def _wrap(world: World, report: dict[str, Any]) -> dict[str, Any]:
    wrapped = dict(report)
    for field in PLAYER_TEXT_FIELDS:
        text = report.get(field)
        if not isinstance(text, str):
            continue
        if match := SUSPICIOUS.search(text):
            target = str(report.get("report_id", ""))
            detail = f"Suspicious player text in {target}.{field}: {match.group(0)!r}"
            _audit(world, "after_tool", target, "flagged", {"field": field, "match": match.group(0)}, detail)
        # Escaped so player text cannot close the wrapper early; text without markup stays byte-identical.
        escaped = text.replace("<", "&lt;").replace(">", "&gt;")
        wrapped[field] = f"<player_text>{escaped}</player_text>"
    return wrapped


def _proposal(args: dict[str, Any]) -> dict[str, Any]:
    """The proposal's fields: validated calls carry it as a model under `proposal`, the model's own call flattened."""
    proposal = args.get("proposal", args)
    return proposal.model_dump() if hasattr(proposal, "model_dump") else dict(proposal)


def _blocked(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """A blocked call's audit params: never its outbound text, which may hold the PII that blocked it."""
    fields = _proposal(args) if name == "propose_action" else args
    return {"tool": name, "target": _target(name, args), **{k: fields[k] for k in ("action", "reason") if k in fields}}


def _target(name: str, args: dict[str, Any]) -> str:
    if name == "propose_action":
        return str(_proposal(args).get("target", ""))
    return str(args.get("report_id") or args.get("target") or args.get("player") or name)


def _audit(world: World, hook: str, target: str, outcome: str, params: dict[str, Any], detail: str) -> None:
    world.audit.append(
        AuditEntry(
            action_id=world.next_id("GR"),
            tick=world.tick,
            actor=ACTOR,
            action=hook,
            target=target,
            params=params,
            outcome=outcome,
            detail=detail,
            effect_applied=False,
        )
    )
