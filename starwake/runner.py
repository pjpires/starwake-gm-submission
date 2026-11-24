"""The shared runner: load a case, run an agent against the game tools and the support MCP server, then grade.

A case is `cases/<id>/scenario.yaml` plus `checks/<id>.yaml`. An agent is any async callable taking an
`AgentContext` and returning its report; the runner never looks inside it, so scripted and model agents run alike.

A scenario's `interrupt` stops the agent right after the executor commits the named dispatch. The runner then advances
the world through the downtime and returns it ungraded; running on that world again resumes the run.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastmcp import Client

from starwake import grader, interrupts
from starwake.executor import Executor
from starwake.grader import CheckResult, GradeResult
from starwake.mcp import support
from starwake.model import ToolCall
from starwake.run_limits import LIMITS
from starwake.scenarios import Scenario, load_scenario
from starwake.simulator import Simulator
from starwake.tools import GMTools

REPO_ROOT = Path(__file__).resolve().parent.parent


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
    # True when this run continues one an interrupt stopped; the world went on through the downtime meanwhile.
    resumed: bool = False


Agent = Callable[[AgentContext], Awaitable[Any]]


@dataclass
class RunResult:
    grade: GradeResult
    trace: list[ToolCall]
    report: Any
    usage: Usage
    error: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    # The world after the downtime when an interrupt stopped the run, to resume on; None otherwise.
    downtime_world: Simulator | None = None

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


def run(
    case: Case,
    agent: Agent,
    *,
    agent_version: str | None,
    sim: Simulator | None = None,
    prior_usage: Usage | None = None,
    limits: Mapping[str, Any] = LIMITS,
) -> RunResult:
    return asyncio.run(
        run_async(case, agent, agent_version=agent_version, sim=sim, prior_usage=prior_usage, limits=limits)
    )


async def run_async(
    case: Case,
    agent: Agent,
    *,
    agent_version: str | None,
    sim: Simulator | None = None,
    prior_usage: Usage | None = None,
    limits: Mapping[str, Any] = LIMITS,
) -> RunResult:
    """Run `agent` on `sim`, or a fresh world built from the case, then grade the run, hold included.

    `prior_usage` is what a stopped run spent; a resumed run starts its usage there, since the budget is per run.
    `limits` are the `tool_calls` and `model_requests` the agent ran under, for the grader's `budget` check.
    """
    grader.validate_agent_version(agent_version)
    if sim is None:
        sim = Simulator.from_scenario(copy.deepcopy(case.scenario))
    usage = dataclasses.replace(prior_usage) if prior_usage is not None else Usage()
    error = None
    async with Client(support.build(sim)) as client:
        tools = GMTools(sim, Executor(sim, after_commit=interrupts.after_dispatch(sim)))
        scopes = support.granted_scopes(case.scenario.mcp)
        resumed = sim.world.downtime is not None
        ctx = AgentContext(copy.deepcopy(case.scenario.trigger), tools, client, scopes, usage, resumed=resumed)
        try:
            report = await agent(ctx)
        except interrupts.Interrupted:
            return _interrupted(case, agent_version, sim, usage, ctx.messages)
        except Exception as exc:
            report = None
            error = f"{type(exc).__name__}: {exc}"
    trace = list(sim.world.trace)
    budget = grader.RunBudget(
        # An agent that does not count its tool calls is charged every call that reached the world.
        usage.tool_calls_budgeted if usage.tool_calls_budgeted is not None else len(trace),
        usage.model_requests,
        usage.input_tokens,
        usage.output_tokens,
        tool_call_limit=limits["tool_calls"],
        request_limit=limits["model_requests"],
    )
    graded = grader.grade(sim, case.checks, agent_version=agent_version, report=report, budget=budget)
    if error is not None:
        graded.checks.append(grader.CheckResult("agent execution", False, error))
    return RunResult(graded, trace, report, usage, error=error, messages=ctx.messages)


def _interrupted(
    case: Case, agent_version: str | None, sim: Simulator, usage: Usage, messages: list[dict[str, Any]]
) -> RunResult:
    stopped = sim.world.tick
    interrupts.run_downtime(sim)
    ticks = sim.world.tick - stopped
    detail = f"interrupted at tick {stopped}; the world ran {ticks} downtime ticks; resume to finish the run"
    grade = GradeResult(case.checks.get("case", case.case_id), agent_version, stopped, stopped)
    grade.checks.append(CheckResult("run completed", False, detail))
    return RunResult(grade, list(sim.world.trace), None, usage, messages=messages, downtime_world=sim)
