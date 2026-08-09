"""Cost-aware batching: batching follows compute cost, not request count.

Requests are rarely the same size.  If a short input is batched together with
a much longer one, the short input is padded to the longer length and the GPU
spends part of the pass computing padding.  The engine therefore groups
requests by estimated compute cost (units: tokens, pages, pairs, images), so
inputs of similar size share a batch and padding waste stays small.

The module also provides naive fixed-count batching so the two policies can be
compared on the same request stream.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from .catalog import ServingConfig

_req_counter = itertools.count()


@dataclass
class Request:
    alias: str            # catalog model the request targets
    payload: dict         # model-specific input
    units: int            # estimated compute cost of this request
    submitted_at: float   # virtual time the gateway accepted it
    req_id: int = field(default_factory=lambda: next(_req_counter))
    result: dict | None = None


@dataclass
class Batch:
    alias: str
    requests: list[Request]

    @property
    def actual_units(self) -> int:
        return sum(r.units for r in self.requests)

    @property
    def padded_units(self) -> int:
        """Every request in a batch is padded to the longest request in it."""
        if not self.requests:
            return 0
        return max(r.units for r in self.requests) * len(self.requests)

    @property
    def padding_waste(self) -> int:
        return self.padded_units - self.actual_units


def cost_aware_batches(
    requests: list[Request],
    cfg: ServingConfig,
    similarity: float = 1.5,
) -> list[Batch]:
    """Group requests with similar compute costs.

    Requests are sorted by cost and packed greedily; a batch is closed when the
    next request would exceed the model's padded-unit budget or would be more
    than `similarity` times the smallest request in the batch (which is what
    creates padding waste).
    """
    if not requests:
        return []
    ordered = sorted(requests, key=lambda r: r.units)
    batches: list[Batch] = []
    current: list[Request] = []
    for req in ordered:
        if current:
            smallest = current[0].units
            prospective_padded = req.units * (len(current) + 1)
            too_dissimilar = smallest > 0 and req.units > similarity * smallest
            over_budget = prospective_padded > cfg.max_batch_units
            if too_dissimilar or over_budget:
                batches.append(Batch(cfg.alias, current))
                current = []
        current.append(req)
    if current:
        batches.append(Batch(cfg.alias, current))
    return batches


def fixed_count_batches(requests: list[Request], cfg: ServingConfig, batch_size: int = 16) -> list[Batch]:
    """Naive policy: take the next `batch_size` requests in arrival order."""
    ordered = sorted(requests, key=lambda r: r.submitted_at)
    return [
        Batch(cfg.alias, ordered[i : i + batch_size])
        for i in range(0, len(ordered), batch_size)
    ]


def padding_report(batches: list[Batch]) -> dict:
    actual = sum(b.actual_units for b in batches)
    padded = sum(b.padded_units for b in batches)
    waste = padded - actual
    return {
        "batches": len(batches),
        "actual_units": actual,
        "padded_units": padded,
        "wasted_units": waste,
        "waste_pct": round(100.0 * waste / padded, 1) if padded else 0.0,
    }
