"""Model manager: models load only when they are needed.

If several models share one GPU, you cannot keep every model loaded all the
time and hope the memory works out.  The manager loads a model the first time
a request needs it, keeps it warm for subsequent requests, and when GPU memory
becomes constrained it evicts the least recently used model to make room.  The
card stops being permanently attached to one model and becomes a shared pool
that different models use as traffic moves through the pipeline.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

from .catalog import ServingConfig, lookup
from .clock import VirtualClock
from .gpu import OutOfGPUMemory, SimulatedGPU
from .models import BaseModel, build_model

# Simulated host-to-device transfer bandwidth for weight loading.
LOAD_BANDWIDTH_GB_S = 16.0


@dataclass
class LoadedModel:
    cfg: ServingConfig
    impl: BaseModel
    loaded_at: float
    last_used: float
    calls: int = 0


@dataclass
class ManagerStats:
    loads: int = 0
    evictions: int = 0
    load_seconds: float = 0.0
    per_model_loads: dict = field(default_factory=dict)


class ModelManager:
    def __init__(
        self,
        gpu: SimulatedGPU,
        clock: VirtualClock,
        log: Callable[[str], None] = lambda msg: None,
    ) -> None:
        self.gpu = gpu
        self.clock = clock
        self.log = log
        self._resident: "OrderedDict[str, LoadedModel]" = OrderedDict()
        self.stats = ManagerStats()

    # ----------------------------------------------------------- queries
    def is_resident(self, alias: str) -> bool:
        return lookup(alias).alias in self._resident

    def resident_aliases(self) -> list[str]:
        return list(self._resident)

    # ------------------------------------------------------------- core
    def ensure_loaded(self, name: str) -> LoadedModel:
        """Return the loaded model, loading (and evicting) as needed."""
        cfg = lookup(name)
        if cfg.alias in self._resident:
            lm = self._resident[cfg.alias]
            self._resident.move_to_end(cfg.alias)  # most recently used
            lm.last_used = self.clock.now
            return lm

        if cfg.mem_gb > self.gpu.total_gb:
            raise OutOfGPUMemory(
                f"{cfg.alias} needs {cfg.mem_gb:.1f} GB but {self.gpu.name} "
                f"only has {self.gpu.total_gb:.1f} GB in total"
            )

        # Evict least recently used models until the new one fits.
        while not self.gpu.can_fit(cfg.mem_gb):
            self._evict_lru(reason=f"to fit {cfg.alias}")

        load_s = cfg.cold_load_s + cfg.mem_gb / LOAD_BANDWIDTH_GB_S
        self.clock.advance(load_s)
        self.gpu.add_load(load_s)
        self.gpu.allocate(cfg.alias, cfg.mem_gb)

        lm = LoadedModel(
            cfg=cfg,
            impl=build_model(cfg),
            loaded_at=self.clock.now,
            last_used=self.clock.now,
        )
        self._resident[cfg.alias] = lm
        self.stats.loads += 1
        self.stats.load_seconds += load_s
        self.stats.per_model_loads[cfg.alias] = self.stats.per_model_loads.get(cfg.alias, 0) + 1
        self.log(
            f"[{self.gpu.name}] load  {cfg.alias:<14} ({cfg.mem_gb:>4.1f} GB, {load_s:4.1f}s) "
            f"mem {self.gpu.used_gb:5.1f}/{self.gpu.total_gb:.1f} GB {self.gpu.memory_bar()}"
        )
        return lm

    def _evict_lru(self, reason: str) -> None:
        if not self._resident:
            raise OutOfGPUMemory(
                f"{self.gpu.name} is empty but the requested model still does not fit"
            )
        alias, _lm = self._resident.popitem(last=False)  # least recently used
        freed = self.gpu.free(alias)
        self.stats.evictions += 1
        self.log(
            f"[{self.gpu.name}] evict {alias:<14} (LRU) freeing {freed:.1f} GB {reason}; "
            f"mem {self.gpu.used_gb:5.1f}/{self.gpu.total_gb:.1f} GB {self.gpu.memory_bar()}"
        )

    def release(self, name: str) -> None:
        """Explicitly release one model (used for bundle-style GPU reuse)."""
        cfg = lookup(name)
        if cfg.alias in self._resident:
            self._resident.pop(cfg.alias)
            freed = self.gpu.free(cfg.alias)
            self.log(
                f"[{self.gpu.name}] release {cfg.alias} freeing {freed:.1f} GB "
                f"mem {self.gpu.used_gb:5.1f}/{self.gpu.total_gb:.1f} GB"
            )

    def release_all(self) -> None:
        for alias in list(self._resident):
            self.release(alias)
