"""Simulated time: one tick is 10 minutes, 144 per day. Tool calls move it, model thinking never does."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

TICK_MINUTES = 10
TICKS_PER_DAY = 24 * 60 // TICK_MINUTES


@dataclass(frozen=True)
class SimClock:
    """Tick 0 is midnight of the scenario's start date; warm-up ticks precede the agent's start."""

    start: datetime

    @classmethod
    def from_date(cls, value: str | date) -> SimClock:
        day = value if isinstance(value, date) else date.fromisoformat(str(value))
        return cls(datetime.combine(day, datetime.min.time()))

    def at(self, tick: int) -> datetime:
        return self.start + timedelta(minutes=tick * TICK_MINUTES)

    def timestamp(self, tick: int) -> str:
        return self.at(tick).strftime("%Y-%m-%d %H:%M")

    def day(self, tick: int) -> int:
        return tick // TICKS_PER_DAY
