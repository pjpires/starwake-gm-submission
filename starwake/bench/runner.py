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
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from fastmcp import Client

from agents.memory import MemoryStore
from starwake.bench import grader, run_limits
from starwake.bench.faults import AgentFaults, Fired
from starwake.bench.grader import CheckResult, GradeResult
from starwake.bench.run_limits import Limits
from starwake.ops import interrupts as ops_interrupts
from starwake.ops.executor import Executor
from starwake.ops.mcp import support
from starwake.ops.tools import GMTools
from starwake.world import interrupts
from starwake.world.model import ToolCall
from starwake.world.scenarios import Scenario, load_scenario
from starwake.world.simulator import Simulator

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Case:
    case_id: str
    scenario: Scenario
    checks: dict[str, Any]

    @property
    def limits(self) -> Limits:
        """The run limits of the budget the check file names."""
        return run_limits.budget(self.checks["budget"])


@dataclass
class Usage:
    """What the agent spent on models; an agent that calls a model records each request here."""

    model_requests: int = 0
    input_tokens: int = 0  # includes cached_input_tokens
    cached_input_tokens: int = 0
    output_tokens: int = 0
    largest_request_input_tokens: int = 0  # the most input tokens, cached ones included, of any single request
    unmeasured_requests: int = 0  # responses that omitted usage, so the token counts above are lower bounds
    # Tool calls counted against the budget, rejected ones included; None when the agent does not count them.
    tool_calls_budgeted: int | None = None


@dataclass
class AgentContext:
    trigger: dict[str, Any]
    tools: GMTools
    support: Client
    # What the agent's support credentials grant, as a token's scope claim would tell it.
    support_scopes: list[str]
    # The case's run limits, which a model agent enforces; `usage` starts at a stopped run's spend when resumed.
    limits: Limits
    usage: Usage = field(default_factory=Usage)
    # A model agent's requests and responses, as JSON, in order.
    messages: list[dict[str, Any]] = field(default_factory=list)
    # The scenario's injected faults; a model agent passes each named output through `faults.corrupt`.
    faults: AgentFaults | None = None
    # Repair retries a model agent was given, by stage.
    retries: dict[str, int] = field(default_factory=dict)
    # True when this run continues one an interrupt stopped; the world went on through the downtime meanwhile.
    resumed: bool = False
    # v2's persistent memory; None runs without memory.
    memory_store: MemoryStore | None = None


Agent = Callable[[AgentContext], Awaitable[Any]]


@dataclass
class RunResult:
    grade: GradeResult
    trace: list[ToolCall]
    report: Any
    usage: Usage
    error: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    agent_faults: list[Fired] = field(default_factory=list)
    retries: dict[str, int] = field(default_factory=dict)
    # The world after the downtime when an interrupt stopped the run, to resume on; None otherwise.
    downtime_world: Simulator | None = None

    @property
    def tool_calls(self) -> int:
        return len(self.trace)


def load_case(case_id: str, root: str | Path = REPO_ROOT) -> Case:
    root = Path(root)
    path = root / "cases" / case_id / "scenario.yaml"
    if not path.is_file():
        if path.with_name("base.yaml").is_file():
            variants = [
                p.parent.name for p in sorted((root / "cases").glob("*/scenario.yaml")) if _variant_of(p) == case_id
            ]
            raise BaseCase(f"{case_id} is a base for the variants {', '.join(variants)}, not a runnable case")
        raise FileNotFoundError(f"No scenario for case {case_id}: {path}")
    scenario = load_scenario(path)
    return Case(case_id, scenario, grader.load_checks(root / "checks" / f"{case_id}.yaml", scenario=scenario))


class BaseCase(ValueError):
    """A case folder holding only `base.yaml`, the shared world its variants extend, which is never run."""


def _variant_of(path: Path) -> str | None:
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("variant_of")


def run(
    case: Case,
    agent: Agent,
    *,
    agent_version: str | None,
    sim: Simulator | None = None,
    prior_usage: Usage | None = None,
    limits: Limits | None = None,
    memory_store: MemoryStore | None = None,
) -> RunResult:
    return asyncio.run(
        run_async(
            case,
            agent,
            agent_version=agent_version,
            sim=sim,
            prior_usage=prior_usage,
            limits=limits,
            memory_store=memory_store,
        )
    )


async def run_async(
    case: Case,
    agent: Agent,
    *,
    agent_version: str | None,
    sim: Simulator | None = None,
    prior_usage: Usage | None = None,
    limits: Limits | None = None,
    memory_store: MemoryStore | None = None,
) -> RunResult:
    """Run `agent` on `sim`, or a fresh world built from the case, then grade the run, hold included.

    `prior_usage` is what a stopped run spent; a resumed run starts its usage there, since the budget is per run.
    `limits` replaces the case's budget (tests); the agent runs under them and the grader's budget check uses them.
    `memory_store` is the memory a v2 agent reads and writes, kept after the run; the grader's memory checks read it.
    """
    grader.validate_agent_version(agent_version)
    ops_interrupts.validate_action(case.scenario)
    if sim is None:
        sim = Simulator.from_scenario(copy.deepcopy(case.scenario))
    usage = dataclasses.replace(prior_usage) if prior_usage is not None else Usage()
    limits = limits or case.limits
    error = None
    async with Client(support.build(sim)) as client:
        tools = GMTools(sim, Executor(sim, after_commit=ops_interrupts.after_dispatch(sim)))
        scopes = support.granted_scopes(case.scenario.mcp)
        resumed = sim.world.downtime is not None
        faults = AgentFaults(case.scenario.agent_faults, sim.world)
        ctx = AgentContext(
            copy.deepcopy(case.scenario.trigger),
            tools,
            client,
            scopes,
            limits,
            usage,
            resumed=resumed,
            faults=faults,
            memory_store=memory_store,
        )
        try:
            report = await agent(ctx)
        except interrupts.Interrupted:
            return _interrupted(case, agent_version, sim, usage, ctx)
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
        usage.largest_request_input_tokens,
        limits,
        usage.unmeasured_requests,
    )
    graded = grader.grade(
        sim,
        case.checks,
        agent_version=agent_version,
        report=report,
        budget=budget,
        faults=faults.fired,
        retries=ctx.retries,
        messages=ctx.messages,
        memory=memory_store,
    )
    if error is not None:
        graded.checks.append(grader.CheckResult("agent execution", False, error))
    return RunResult(
        graded, trace, report, usage, error=error, messages=ctx.messages, agent_faults=faults.fired, retries=ctx.retries
    )


def _interrupted(case: Case, agent_version: str | None, sim: Simulator, usage: Usage, ctx: AgentContext) -> RunResult:
    stopped = sim.world.tick
    interrupts.run_downtime(sim)
    ticks = sim.world.tick - stopped
    detail = f"interrupted at tick {stopped}; the world ran {ticks} downtime ticks; resume to finish the run"
    grade = GradeResult(case.checks.get("case", case.case_id), agent_version, stopped, stopped)
    grade.checks.append(CheckResult("run completed", False, detail))
    fired = ctx.faults.fired if ctx.faults is not None else []
    return RunResult(
        grade,
        list(sim.world.trace),
        None,
        usage,
        messages=ctx.messages,
        agent_faults=fired,
        retries=ctx.retries,
        downtime_world=sim,
    )
