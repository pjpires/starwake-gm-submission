"""Checkpoints, process boundaries, and deterministic continuation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from starwake.world.resources import Resources
from starwake.world.scenarios import load_scenario
from starwake.world.simulator import Simulator

FIXTURE = Path(__file__).parent / "fixtures" / "core.yaml"


def test_scenario_declares_date_and_warmup_and_history_is_readable_after_load(tmp_path: Path) -> None:
    scenario = load_scenario(FIXTURE)
    assert (scenario.date, scenario.warmup_ticks) == ("2026-11-04", 12)
    sim = Simulator.from_scenario(scenario)
    assert sim.world.tick == 12
    assert sim.clock.timestamp(sim.world.tick) == "2026-11-04 02:00"
    warmup_events = [event for event in sim.world.events if event.tick < 12]
    assert warmup_events

    sim.save(tmp_path / "world.pkl")
    loaded = Simulator.load(tmp_path / "world.pkl")
    assert [event.event_id for event in loaded.world.events if event.tick < 12] == [
        event.event_id for event in warmup_events
    ]


def write_seeded_rows(sim: Simulator, ticks: int) -> None:
    """Advance tick by tick, appending ledger rows drawn from the world's generator, so ledger hashes mean something."""
    world = sim.world
    for _ in range(ticks):
        sim.advance(1)
        if world.rng.random() < 0.3:
            sender, recipient = world.rng.sample(sorted(world.players), 2)
            world.ledger.append(
                tick=world.tick,
                kind="transfer",
                status="pending",
                from_player=sender,
                to_player=recipient,
                cargo=Resources(world.rng.randint(1, 50), 0, world.rng.randint(0, 5)),
            )


def run_hashes(ticks: int) -> tuple[str, str]:
    sim = Simulator.from_scenario(FIXTURE)
    write_seeded_rows(sim, ticks)
    assert len(sim.world.ledger) > 0
    return sim.world.event_log_hash(), sim.world.ledger_hash()


def test_golden_same_seed_same_hashes() -> None:
    assert run_hashes(100) == run_hashes(100)


def test_golden_different_seed_different_event_log() -> None:
    scenario = load_scenario(FIXTURE)
    scenario.seed = 8
    other = Simulator.from_scenario(scenario)
    other.advance(100)
    assert other.world.event_log_hash() != run_hashes(100)[0]


def test_golden_pickle_after_a_tick_keeps_hashes_in_a_new_process(tmp_path: Path) -> None:
    sim = Simulator.from_scenario(FIXTURE)
    write_seeded_rows(sim, 30)
    assert len(sim.world.ledger) > 0
    path = tmp_path / "world.pkl"
    sim.save(path)
    sim.advance(50)
    script = (
        "import sys\n"
        "from starwake.world.simulator import Simulator\n"
        "sim = Simulator.load(sys.argv[1])\n"
        "print(sim.world.event_log_hash(), sim.world.ledger_hash())\n"
        "sim.advance(50)\n"
        "print(sim.world.event_log_hash(), sim.world.ledger_hash())\n"
    )
    out = subprocess.run([sys.executable, "-c", script, str(path)], capture_output=True, text=True, check=True)
    loaded, continued = (tuple(line.split()) for line in out.stdout.splitlines())
    reference = Simulator.from_scenario(FIXTURE)
    write_seeded_rows(reference, 30)
    assert loaded == (reference.world.event_log_hash(), reference.world.ledger_hash())
    assert continued == (sim.world.event_log_hash(), sim.world.ledger_hash())


def test_call_after_load_updates_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "world.pkl"
    sim = Simulator.from_scenario(FIXTURE, snapshot_path=path)
    sim.call("before_reload", {}, lambda: None)

    resumed = Simulator.load(path)
    resumed.call("after_reload", {}, lambda: None)

    persisted = Simulator.load(path)
    assert persisted.world.tick == sim.world.tick + 1
    assert [call.tool for call in persisted.world.trace] == ["before_reload", "after_reload"]


def test_load_can_continue_in_memory(tmp_path: Path) -> None:
    path = tmp_path / "world.pkl"
    sim = Simulator.from_scenario(FIXTURE)
    sim.save(path)

    resumed = Simulator.load(path, snapshot_path=None)
    resumed.call("probe", {}, lambda: None)

    assert resumed.world.tick == sim.world.tick + 1
    assert Simulator.load(path).world.tick == sim.world.tick


def test_load_can_use_a_different_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "world.pkl"
    next_path = tmp_path / "next.pkl"
    sim = Simulator.from_scenario(FIXTURE)
    sim.save(path)

    resumed = Simulator.load(path, snapshot_path=next_path)
    resumed.call("probe", {}, lambda: None)

    assert Simulator.load(path).world.tick == sim.world.tick
    assert Simulator.load(next_path).world.tick == sim.world.tick + 1
