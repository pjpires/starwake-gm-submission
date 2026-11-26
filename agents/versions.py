"""Model agent versions by name; each maps a model and its settings to an agent the runner can run."""

from __future__ import annotations

import functools

from agents import harness

VERSIONS = {"v1": harness.agent, "v2": functools.partial(harness.agent, layers=True)}
