"""Model agent versions by name; each maps a model and its settings to an agent the runner can run."""

from __future__ import annotations

from agents import harness

VERSIONS = {"v1": harness.agent}
