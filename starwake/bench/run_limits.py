"""Per-run limits by budget: totals across all agents, a resumed run included. The harness enforces them, and the
grader checks every run against them. Each check file names its budget, e.g. `budget: M`.

The only place the numbers live; the runner hands an agent its case's limits.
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


# Tool calls double per budget; a case takes the smallest that holds 1.2 × its reference run's writes plus twice its
# reads. Requests 1.6 × calls; per-request input 2 × the budget's largest v1 request, in 8k steps. See docs/design.md.
BUDGETS = {
    "S": Limits("S", tool_calls=25, model_requests=40, request_input_tokens=24_000),
    "M": Limits("M", tool_calls=50, model_requests=80, request_input_tokens=32_000),
    "L": Limits("L", tool_calls=100, model_requests=160, request_input_tokens=32_000),
}


def budget(name: Any) -> Limits:
    if not isinstance(name, str) or name not in BUDGETS:
        raise ValueError(f"budget must be one of {sorted(BUDGETS)}, not {name!r}")
    return BUDGETS[name]
