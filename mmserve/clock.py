"""A virtual clock.

All GPU work in this project is simulated, so time is simulated too.  Model
loads, evictions, and batch execution advance this clock by the number of
seconds the equivalent real operation would take on the card.  That makes runs
deterministic and lets utilization and cost be computed exactly.
"""

from __future__ import annotations


class VirtualClock:
    def __init__(self) -> None:
        self._now = 0.0

    @property
    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("cannot advance the clock backwards")
        self._now += seconds
        return self._now

    def stamp(self) -> str:
        return f"t={self._now:8.2f}s"
