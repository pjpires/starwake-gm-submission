"""A scripted model for v3's team: each role, told apart by its system prompt, replays its own steps in order.

The last step of a role repeats, so a role asked to repair its output resends it unchanged.
"""

from __future__ import annotations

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

from agents.team import orchestrator

Step = Callable[[Any, AgentInfo], ModelResponse]

ROLES = {
    "Triage": "You are the orchestrator, triaging.",
    "LinkageFinding": "You are the identity analyst.",
    "EconomyFinding": "You are the economy analyst.",
    "EnforcementContract": "You are the orchestrator, planning.",
    "Closure": "You are the orchestrator, closing.",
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
