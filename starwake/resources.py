"""Resource quantities and arithmetic shared by the economy and ledger."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from fractions import Fraction

RESOURCES = ("ferrite", "prismglass", "helium3")


@dataclass(frozen=True)
class Resources:
    ferrite: int = 0
    prismglass: int = 0
    helium3: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, int] | None) -> Resources:
        data = data or {}
        unknown = set(data) - set(RESOURCES)
        if unknown:
            raise ValueError(f"Unknown resources: {sorted(unknown)}")
        return cls(**{name: int(data.get(name, 0)) for name in RESOURCES})

    def __add__(self, other: Resources) -> Resources:
        return Resources(*(getattr(self, n) + getattr(other, n) for n in RESOURCES))

    def __sub__(self, other: Resources) -> Resources:
        return Resources(*(getattr(self, n) - getattr(other, n) for n in RESOURCES))

    def covers(self, other: Resources) -> bool:
        return all(getattr(self, n) >= getattr(other, n) for n in RESOURCES)

    def scaled(self, factor: float) -> Resources:
        """Each amount times `factor`, rounded down so scaling never adds a fractional unit."""
        if factor == 1:
            return self
        ratio = Fraction(str(factor))
        return Resources(*(math.floor(getattr(self, n) * ratio) for n in RESOURCES))

    def min(self, other: Resources) -> Resources:
        return Resources(*(min(getattr(self, n), getattr(other, n)) for n in RESOURCES))

    def total(self) -> int:
        return self.ferrite + self.prismglass + self.helium3

    def to_dict(self) -> dict[str, int]:
        return asdict(self)
