"""Shared queue and gateway: one queue sees all the work.

With separate serving processes, each model sees only its own requests; the
document server does not know what the reranker is waiting for.  Here the
gateway publishes every request, for every model, into one common pool.
Workers pull from that pool, which gives the serving layer a view of the
workload across models instead of forcing each process to make scheduling
decisions in isolation.

The scheduling policy is residency-aware: work for a model that is already
loaded on the GPU is preferred (it avoids a swap), unless some other model's
oldest request has been waiting too long, in which case fairness wins.
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Iterable

from .batching import Request

STARVATION_LIMIT_S = 30.0


class SharedQueue:
    def __init__(self) -> None:
        self._pending: deque[Request] = deque()
        self.total_published = 0

    def publish(self, request: Request) -> None:
        self._pending.append(request)
        self.total_published += 1

    def publish_many(self, requests: Iterable[Request]) -> None:
        for r in requests:
            self.publish(r)

    def __len__(self) -> int:
        return len(self._pending)

    def pending_aliases(self) -> dict[str, float]:
        """Model alias -> oldest submitted_at among its pending requests."""
        oldest: dict[str, float] = {}
        for r in self._pending:
            if r.alias not in oldest or r.submitted_at < oldest[r.alias]:
                oldest[r.alias] = r.submitted_at
        return oldest

    def next_alias(self, resident: set[str], now: float) -> str | None:
        """Pick which model a worker should serve next (global view)."""
        oldest = self.pending_aliases()
        if not oldest:
            return None
        overall_alias = min(oldest, key=lambda a: oldest[a])
        # Fairness guard: nothing waits forever behind resident models.
        if now - oldest[overall_alias] > STARVATION_LIMIT_S:
            return overall_alias
        resident_with_work = [a for a in oldest if a in resident]
        if resident_with_work:
            return min(resident_with_work, key=lambda a: oldest[a])
        return overall_alias

    def take_all_for(self, alias: str) -> list[Request]:
        taken = [r for r in self._pending if r.alias == alias]
        self._pending = deque(r for r in self._pending if r.alias != alias)
        return taken


class Gateway:
    """Front door: turns API calls into published requests."""

    def __init__(self, queue: SharedQueue, clock_now: Callable[[], float]) -> None:
        self.queue = queue
        self._now = clock_now

    def submit(self, alias: str, payload: dict, units: int) -> Request:
        req = Request(alias=alias, payload=payload, units=max(1, int(units)), submitted_at=self._now())
        self.queue.publish(req)
        return req
