"""Model agent versions by name; each maps a model and its settings to an agent the runner can run."""

from __future__ import annotations

import functools

from agents import single
from agents.team import orchestrator

VERSIONS = {
    "v1": functools.partial(single.agent, layers=False),
    "v2": functools.partial(single.agent, layers=True),
    "v3": orchestrator.agent,
}
