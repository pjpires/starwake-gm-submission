"""Simulated time and calendar boundaries."""

from starwake.world.clock import TICK_MINUTES, TICKS_PER_DAY, SimClock


def test_one_tick_is_ten_minutes() -> None:
    assert TICK_MINUTES == 10
    assert TICKS_PER_DAY == 144
    clock = SimClock.from_date("2026-11-04")
    assert clock.timestamp(0) == "2026-11-04 00:00"
    assert clock.timestamp(1) == "2026-11-04 00:10"
    assert clock.timestamp(TICKS_PER_DAY) == "2026-11-05 00:00"
