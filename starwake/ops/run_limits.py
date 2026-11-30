"""Per-run limits by budget: totals across all agents, a resumed run included. The agent builder enforces them, and the
grader checks every run against them. Each check file names its budget, e.g. `budget: M`.

The only place the numbers live; the runner hands an agent its case's limits, and `Usage` records what it spent.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Limits:
    budget: str
    tool_calls: int
    model_requests: int
    request_input_tokens: int  # input tokens of any single model request, cached ones included

    def record(self) -> dict[str, Any]:
        """The limits as a run file stores them."""
        return dataclasses.asdict(self)


# A case takes the smallest budget that holds 1.2 × its reference run's writes plus twice its reads. Request limits
# sit far above observed use; per-request input 2 × the budget's largest v1 request, in 8k steps. See docs/design.md.
BUDGETS = {
    "S": Limits("S", tool_calls=40, model_requests=40, request_input_tokens=24_000),
    "M": Limits("M", tool_calls=75, model_requests=80, request_input_tokens=32_000),
    "L": Limits("L", tool_calls=150, model_requests=160, request_input_tokens=32_000),
}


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


def budget(name: Any) -> Limits:
    if not isinstance(name, str) or name not in BUDGETS:
        raise ValueError(f"budget must be one of {sorted(BUDGETS)}, not {name!r}")
    return BUDGETS[name]
