"""The shared runner: load a case, run an agent against the game tools and the support MCP server, then grade.

A case is `cases/<id>/scenario.yaml` plus `checks/<id>.yaml`. An agent is any async callable taking an
`AgentContext` and returning its report; the runner never looks inside it, so scripted and model agents run alike.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastmcp import Client

from starwake import grader
from starwake.executor import Executor
from starwake.grader import GradeResult
from starwake.mcp import support
from starwake.model import ToolCall
from starwake.scenarios import Scenario, load_scenario
from starwake.simulator import Simulator
from starwake.tools import GMTools

REPO_ROOT = Path(__file__).resolve().parent.parent
# Per-run totals across all agents.
TOOL_CALL_BUDGET = 40
MODEL_REQUEST_BUDGET = 30


@dataclass
class Case:
    case_id: str
    scenario: Scenario
    checks: dict[str, Any]


@dataclass
class Usage:
    """What the agent spent on models; an agent that calls a model records each request here."""

    model_requests: int = 0
    input_tokens: int = 0  # includes cached_input_tokens
    cached_input_tokens: int = 0
    output_tokens: int = 0
    # Tool calls counted against the budget, rejected ones included; None when the agent does not count them.
    tool_calls_budgeted: int | None = None


@dataclass
class AgentContext:
    trigger: dict[str, Any]
    tools: GMTools
    support: Client
    # What the agent's support credentials grant, as a token's scope claim would tell it.
    support_scopes: list[str]
    usage: Usage = field(default_factory=Usage)
    # A model agent's requests and responses, as JSON, in order.
    messages: list[dict[str, Any]] = field(default_factory=list)


Agent = Callable[[AgentContext], Awaitable[Any]]


@dataclass
class RunResult:
    grade: GradeResult
    trace: list[ToolCall]
    report: Any
    usage: Usage
    error: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)

    @property
    def tool_calls(self) -> int:
        return len(self.trace)


def load_case(case_id: str, root: str | Path = REPO_ROOT) -> Case:
    root = Path(root)
    path = root / "cases" / case_id / "scenario.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"No scenario for case {case_id}: {path}")
    scenario = load_scenario(path)
    return Case(case_id, scenario, grader.load_checks(root / "checks" / f"{case_id}.yaml", scenario=scenario))


def run(case: Case, agent: Agent, *, agent_version: str) -> RunResult:
    return asyncio.run(run_async(case, agent, agent_version=agent_version))


async def run_async(case: Case, agent: Agent, *, agent_version: str) -> RunResult:
    """Run `agent` on a fresh world built from the case, then grade the run, hold included."""
    grader.validate_agent_version(agent_version)
    sim = Simulator.from_scenario(copy.deepcopy(case.scenario))
    usage = Usage()
    error = None
    async with Client(support.build(sim)) as client:
        scopes = support.granted_scopes(case.scenario.mcp)
        ctx = AgentContext(copy.deepcopy(case.scenario.trigger), GMTools(sim, Executor(sim)), client, scopes, usage)
        try:
            report = await agent(ctx)
        except Exception as exc:
            report = None
            error = f"{type(exc).__name__}: {exc}"
    trace = list(sim.world.trace)
    graded = grader.grade(sim, case.checks, agent_version=agent_version, report=report)
    if error is not None:
        graded.checks.append(grader.CheckResult("agent execution", False, error))
    return RunResult(graded, trace, report, usage, error=error, messages=ctx.messages)
