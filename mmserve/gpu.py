"""Simulated GPU device with a memory ledger.

The card does two things in this simulation: it holds model weights (a memory
ledger with a hard capacity) and it accumulates busy time (compute seconds and
load seconds).  Utilization is busy time divided by how long the card was held,
which is the number that decides the bill: GPU infrastructure is paid for by
the time you hold it, not by how many seconds it is actually computing.
"""

from __future__ import annotations


class OutOfGPUMemory(RuntimeError):
    """Raised when an allocation cannot fit even after evicting everything."""


class SimulatedGPU:
    def __init__(self, name: str = "gpu0", total_gb: float = 24.0) -> None:
        self.name = name
        self.total_gb = float(total_gb)
        self.allocations: dict[str, float] = {}
        self.busy_compute_s = 0.0   # seconds spent running batches
        self.busy_load_s = 0.0      # seconds spent loading weights (swap overhead)

    # ------------------------------------------------------------- memory
    @property
    def used_gb(self) -> float:
        return round(sum(self.allocations.values()), 3)

    @property
    def free_gb(self) -> float:
        return round(self.total_gb - self.used_gb, 3)

    def can_fit(self, gb: float) -> bool:
        return self.used_gb + gb <= self.total_gb + 1e-9

    def allocate(self, alias: str, gb: float) -> None:
        if alias in self.allocations:
            raise ValueError(f"{alias} is already resident on {self.name}")
        if not self.can_fit(gb):
            raise OutOfGPUMemory(
                f"{self.name}: cannot fit {alias} ({gb:.1f} GB); "
                f"{self.free_gb:.1f} GB free of {self.total_gb:.1f} GB"
            )
        self.allocations[alias] = gb

    def free(self, alias: str) -> float:
        return self.allocations.pop(alias)

    # -------------------------------------------------------------- time
    def add_compute(self, seconds: float) -> None:
        self.busy_compute_s += seconds

    def add_load(self, seconds: float) -> None:
        self.busy_load_s += seconds

    @property
    def busy_s(self) -> float:
        return self.busy_compute_s + self.busy_load_s

    def utilization(self, held_s: float) -> float:
        """Fraction of the held time the card spent doing anything at all."""
        if held_s <= 0:
            return 0.0
        return min(1.0, self.busy_s / held_s)

    def memory_bar(self, width: int = 30) -> str:
        filled = int(round(width * self.used_gb / self.total_gb)) if self.total_gb else 0
        return "[" + "#" * filled + "." * (width - filled) + "]"
