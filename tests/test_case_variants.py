"""C04 and C07 as a base plus variants: each b variant is its base's world with one intended difference."""

from __future__ import annotations

from typing import Any

import pytest

from starwake.bench import runner
from starwake.world.scenarios import Scenario, load_scenario

IGNORED = ("scenario_id", "title", "path", "base_path")


def world(scenario: Scenario, difference: str) -> dict[str, Any]:
    return {k: v for k, v in vars(scenario).items() if k not in (*IGNORED, difference)}


@pytest.mark.parametrize(("variant", "base", "difference"), [("C04b", "C04", "approver"), ("C07b", "C07", "interrupt")])
def test_the_b_variants_differ_from_their_base_only_where_intended(variant: str, base: str, difference: str) -> None:
    new = runner.load_case(variant).scenario
    resolved_base = load_scenario(runner.REPO_ROOT / "cases" / base / "base.yaml")
    assert world(new, difference) == world(resolved_base, difference)
    assert getattr(new, difference) != getattr(resolved_base, difference)


@pytest.mark.parametrize("base", ["C04", "C07"])
def test_the_bases_are_not_runnable(base: str) -> None:
    with pytest.raises(runner.BaseCase):
        runner.load_case(base)
