"""The inference engine: five models, three primitives, one serving layer.

Every request, no matter which model it targets, flows the same way:

    client -> gateway -> shared queue -> scheduler -> cost-aware batcher
           -> model manager (load / LRU-evict on the simulated GPU) -> model

The engine exposes the three primitives the pipeline needs:

- extract():  document parsing, entity extraction, zero-shot detection
- score():    cross-encoder reranking of candidates against a query
- generate(): text generation, optionally locked to a JSON schema

The models can be different underneath, but the serving interface is not.
"""

from __future__ import annotations

import math
import os
from typing import Any

from .batching import Batch, Request, cost_aware_batches, padding_report
from .catalog import lookup
from .clock import VirtualClock
from .gpu import SimulatedGPU
from .manager import ModelManager
from .queueing import Gateway, SharedQueue

CHARS_PER_PAGE = 1800


class InferenceEngine:
    def __init__(self, gpu_mem_gb: float | None = None, verbose_events: bool = True) -> None:
        if gpu_mem_gb is None:
            gpu_mem_gb = float(os.environ.get("MMSERVE_GPU_MEM_GB", "12"))
        self.clock = VirtualClock()
        self.events: list[str] = []
        self._verbose = verbose_events
        self.gpu = SimulatedGPU("gpu0", total_gb=gpu_mem_gb)
        self.manager = ModelManager(self.gpu, self.clock, log=self._log)
        self.queue = SharedQueue()
        self.gateway = Gateway(self.queue, clock_now=lambda: self.clock.now)
        self.executed_batches: list[Batch] = []

    # ------------------------------------------------------------ logging
    def _log(self, msg: str) -> None:
        self.events.append(f"{self.clock.stamp()}  {msg}")

    # ------------------------------------------------------- cost model
    @staticmethod
    def _units_for(cfg_unit: str, payload: dict) -> int:
        if cfg_unit == "page":
            return max(1, math.ceil(len(payload.get("text", "")) / CHARS_PER_PAGE))
        if cfg_unit == "token":
            text = payload.get("text") or payload.get("prompt") or ""
            return max(1, len(text.split()))
        if cfg_unit == "pair-token":
            return max(1, len(payload.get("query", "").split()) + len(payload.get("candidate", "").split()))
        if cfg_unit == "image":
            return 1
        return 1

    # -------------------------------------------------------- scheduler
    def drain(self) -> None:
        """Process everything in the shared queue, batch by batch."""
        while len(self.queue):
            alias = self.queue.next_alias(set(self.manager.resident_aliases()), self.clock.now)
            if alias is None:
                break
            requests = self.queue.take_all_for(alias)
            cfg = lookup(alias)
            for batch in cost_aware_batches(requests, cfg):
                self._execute(batch)

    def _execute(self, batch: Batch) -> None:
        cfg = lookup(batch.alias)
        loaded = self.manager.ensure_loaded(cfg.alias)
        results = loaded.impl.run([r.payload for r in batch.requests])
        compute_s = batch.padded_units * cfg.unit_cost_ms / 1000.0
        if cfg.decode_cost_ms:
            generated = sum(r.get("usage", {}).get("completion_tokens", 0) for r in results)
            compute_s += generated * cfg.decode_cost_ms / 1000.0
        self.clock.advance(compute_s)
        self.gpu.add_compute(compute_s)
        loaded.calls += len(batch.requests)
        loaded.last_used = self.clock.now
        for req, res in zip(batch.requests, results):
            req.result = res
        self.executed_batches.append(batch)
        if self._verbose:
            self._log(
                f"[batch] {cfg.alias:<14} n={len(batch.requests):<3} "
                f"units={batch.actual_units:>5} padded={batch.padded_units:>5} "
                f"compute={compute_s:6.2f}s"
            )

    # ------------------------------------------------------- primitives
    def extract(self, model: str, items: list[dict], **params: Any) -> list[dict]:
        """Run an extraction-family model (parser, NER, detector) on items."""
        cfg = lookup(model)
        if cfg.primitive != "extract":
            raise ValueError(f"{cfg.alias} is served by the {cfg.primitive!r} primitive, not extract")
        requests = []
        for item in items:
            payload = {**item, **params}
            units = self._units_for(cfg.unit, payload)
            requests.append(self.gateway.submit(cfg.alias, payload, units))
        self.drain()
        return [r.result for r in requests]

    def score(self, model: str, query: dict, candidates: list[dict]) -> dict:
        """Rerank candidates against a query with a cross-encoder."""
        cfg = lookup(model)
        if cfg.primitive != "score":
            raise ValueError(f"{cfg.alias} is served by the {cfg.primitive!r} primitive, not score")
        requests = []
        for i, cand in enumerate(candidates):
            payload = {
                "query": query["text"],
                "candidate": cand["text"],
                "item_id": cand.get("item_id", f"item-{i}"),
            }
            requests.append(self.gateway.submit(cfg.alias, payload, self._units_for(cfg.unit, payload)))
        self.drain()
        scored = sorted((r.result for r in requests), key=lambda s: -s["score"])
        return {
            "scores": [
                {"item_id": s["item_id"], "score": s["score"], "rank": rank}
                for rank, s in enumerate(scored)
            ]
        }

    def generate(
        self,
        model: str,
        prompt: str,
        max_new_tokens: int = 512,
        json_schema: dict | None = None,
    ) -> dict:
        cfg = lookup(model)
        if cfg.primitive != "generate":
            raise ValueError(f"{cfg.alias} is served by the {cfg.primitive!r} primitive, not generate")
        payload = {"prompt": prompt, "max_new_tokens": max_new_tokens, "json_schema": json_schema}
        req = self.gateway.submit(cfg.alias, payload, self._units_for(cfg.unit, payload))
        self.drain()
        return req.result

    # ------------------------------------------------------------ stats
    def stats(self) -> dict:
        held_s = self.clock.now
        return {
            "virtual_time_s": round(held_s, 2),
            "gpu": {
                "name": self.gpu.name,
                "mem_used_gb": self.gpu.used_gb,
                "mem_total_gb": self.gpu.total_gb,
                "busy_compute_s": round(self.gpu.busy_compute_s, 2),
                "busy_load_s": round(self.gpu.busy_load_s, 2),
                "utilization_pct": round(100 * self.gpu.utilization(held_s), 1),
            },
            "resident_models": self.manager.resident_aliases(),
            "loads": self.manager.stats.loads,
            "evictions": self.manager.stats.evictions,
            "requests_served": self.queue.total_published,
            "batching": padding_report(self.executed_batches),
        }
