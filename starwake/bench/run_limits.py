"""Per-run totals across all agents: the harness enforces them, and the grader checks every run against them.

A module of its own so agent code can import the limits without importing the runner or the grader.
"""

TOOL_CALLS = 40
MODEL_REQUESTS = 30
LIMITS = {"tool_calls": TOOL_CALLS, "model_requests": MODEL_REQUESTS}
