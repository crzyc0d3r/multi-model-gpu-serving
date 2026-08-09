"""GPU placement comparison: what the serving choice does to the bill.

Replays the same synthetic claim workload under three placements:

A. dedicated   - every model gets its own GPU (5 cards, always resident)
B. shared-1    - one GPU, models loaded on demand with LRU eviction, claims
                 processed in waves so each model bundle is loaded, used, and
                 released (single-GPU reuse)
C. bundles-2   - two GPUs, a config-change split: parsing/NER/reranking on one
                 card, detection/generation on the other

GPU infrastructure is paid for by the time you hold it, not by the seconds it
computes, so the table reports held GPU-time, busy time, utilization, and the
resulting cost.  A second table compares fixed-count batching against
cost-aware batching on the reranker's variable-length pair stream.
"""

from __future__ import annotations

import numpy as np

from .batching import Request, cost_aware_batches, fixed_count_batches, padding_report
from .catalog import CATALOG, lookup
from .clock import VirtualClock
from .gpu import SimulatedGPU
from .manager import ModelManager

STAGE_ALIASES = ["docling", "gliner2", "bge-reranker", "grounding-dino", "qwen3.5"]
STAGE_LABELS = ["parse", "ner", "rerank", "detect", "generate"]


# ----------------------------------------------------------------- workload
def sample_claims(n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    claims = []
    for i in range(n):
        claims.append(
            {
                "claim_id": i,
                "pages": int(rng.integers(3, 7)),                    # docling units
                "ner_tokens": int(rng.integers(350, 750)),           # gliner2 units
                "pair_tokens": [int(u) for u in rng.integers(60, 140, size=4)],  # per rerank pair
                "images": 1,                                         # grounding-dino units
                "prompt_tokens": int(rng.integers(550, 950)),        # qwen prefill units
                "decode_tokens": int(rng.integers(140, 260)),        # qwen generated tokens
            }
        )
    return claims


def stage_units(claim: dict, stage: int) -> list[int]:
    """Unit counts for one claim at one stage (rerank has one entry per pair)."""
    if stage == 0:
        return [claim["pages"]]
    if stage == 1:
        return [claim["ner_tokens"]]
    if stage == 2:
        return list(claim["pair_tokens"])
    if stage == 3:
        return [claim["images"]]
    return [claim["prompt_tokens"]]


def stage_seconds(claim: dict, stage: int) -> float:
    """Unbatched service time of one claim at one stage."""
    cfg = lookup(STAGE_ALIASES[stage])
    seconds = sum(stage_units(claim, stage)) * cfg.unit_cost_ms / 1000.0
    if stage == 4:
        seconds += claim["decode_tokens"] * cfg.decode_cost_ms / 1000.0
    return seconds


def _load_seconds(alias: str) -> float:
    from .manager import LOAD_BANDWIDTH_GB_S

    cfg = lookup(alias)
    return cfg.cold_load_s + cfg.mem_gb / LOAD_BANDWIDTH_GB_S


# ---------------------------------------------------------------- scenarios
def dedicated(claims: list[dict]) -> dict:
    """Five machines, one per model; classic flow-shop timeline."""
    n, k = len(claims), 5
    t = np.array([[stage_seconds(c, s) for s in range(k)] for c in claims])
    finish = np.zeros((n, k))
    for i in range(n):
        for s in range(k):
            prev_claim = finish[i - 1, s] if i else 0.0
            prev_stage = finish[i, s - 1] if s else 0.0
            finish[i, s] = max(prev_claim, prev_stage) + t[i, s]
    makespan = float(finish[-1, -1])
    busy = t.sum(axis=0)
    return {
        "name": "A. dedicated GPU per model",
        "gpus": k,
        "makespan": makespan,
        "busy": float(busy.sum()),
        "load_overhead": 0.0,
        "per_stage_busy": {STAGE_LABELS[s]: float(busy[s]) for s in range(k)},
    }


def shared_single_gpu(claims: list[dict], gpu_mem_gb: float, wave_size: int) -> dict:
    """One GPU, on-demand loading with LRU eviction, wave scheduling.

    Uses the real ModelManager, so the loads and evictions in the result are
    exactly what the engine would do: load a bundle, run its calls, and let
    LRU release it when the next bundle needs the memory.
    """
    clock = VirtualClock()
    gpu = SimulatedGPU("shared0", total_gb=gpu_mem_gb)
    events: list[str] = []
    manager = ModelManager(gpu, clock, log=events.append)
    for start in range(0, len(claims), wave_size):
        wave = claims[start : start + wave_size]
        for stage, alias in enumerate(STAGE_ALIASES):
            cfg = lookup(alias)
            manager.ensure_loaded(alias)  # may evict LRU models; advances the clock
            requests = [
                Request(alias, {}, units, submitted_at=clock.now)
                for claim in wave
                for units in stage_units(claim, stage)
            ]
            compute = sum(
                b.padded_units * cfg.unit_cost_ms / 1000.0
                for b in cost_aware_batches(requests, cfg)
            )
            if stage == 4:
                compute += sum(c["decode_tokens"] for c in wave) * cfg.decode_cost_ms / 1000.0
            clock.advance(compute)
            gpu.add_compute(compute)
    return {
        "name": "B. one shared GPU (LRU + waves)",
        "gpus": 1,
        "makespan": clock.now,
        "busy": gpu.busy_s,
        "load_overhead": gpu.busy_load_s,
        "loads": manager.stats.loads,
        "evictions": manager.stats.evictions,
        "events": events,
    }


def two_bundles(claims: list[dict]) -> dict:
    """Two GPUs split by config: docling+gliner2+bge-reranker / dino+qwen."""
    n = len(claims)
    t1 = np.array([sum(stage_seconds(c, s) for s in range(3)) for c in claims])
    t2 = np.array([sum(stage_seconds(c, s) for s in (3, 4)) for c in claims])
    load1 = sum(_load_seconds(a) for a in STAGE_ALIASES[:3])
    load2 = sum(_load_seconds(a) for a in STAGE_ALIASES[3:])
    f1 = np.zeros(n)
    f2 = np.zeros(n)
    for i in range(n):
        f1[i] = max(f1[i - 1] if i else load1, load1) + t1[i]
        f2[i] = max(f2[i - 1] if i else load2, f1[i], load2) + t2[i]
    makespan = float(f2[-1])
    return {
        "name": "C. two GPUs, bundle split",
        "gpus": 2,
        "makespan": makespan,
        "busy": float(t1.sum() + t2.sum() + load1 + load2),
        "load_overhead": load1 + load2,
    }


# ------------------------------------------------------------------- report
def run_comparison(
    n_claims: int = 40,
    seed: int = 7,
    gpu_mem_gb: float = 12.0,
    wave_size: int = 8,
    price_per_gpu_hr: float = 0.80,
) -> None:
    claims = sample_claims(n_claims, seed)
    scenarios = [
        dedicated(claims),
        shared_single_gpu(claims, gpu_mem_gb, wave_size),
        two_bundles(claims),
    ]

    print("=" * 76)
    print(f"PLACEMENT COMPARISON  -  {n_claims} claims, seed {seed}, "
          f"shared GPU {gpu_mem_gb:.0f} GB, wave {wave_size}, ${price_per_gpu_hr:.2f}/GPU-hr")
    print("=" * 76)
    header = (f"{'scenario':<34}{'gpus':>5}{'makespan':>10}{'busy':>9}"
              f"{'util':>7}{'held GPU-s':>12}{'$ / 1k claims':>15}")
    print(header)
    print("-" * len(header))
    base_cost = None
    for sc in scenarios:
        held = sc["gpus"] * sc["makespan"]
        util = 100.0 * sc["busy"] / held if held else 0.0
        cost_1k = held / n_claims * 1000 / 3600.0 * price_per_gpu_hr
        if base_cost is None:
            base_cost = cost_1k
        rel = cost_1k / base_cost if base_cost else 0.0
        print(
            f"{sc['name']:<34}{sc['gpus']:>5}{sc['makespan']:>9.1f}s{sc['busy']:>8.1f}s"
            f"{util:>6.1f}%{held:>11.1f}s{cost_1k:>11.2f} ({rel:4.2f}x)"
        )

    ded = scenarios[0]
    print("\nWhy the dedicated setup wastes money (per-GPU utilization):")
    for label, busy in ded["per_stage_busy"].items():
        util = 100.0 * busy / ded["makespan"]
        bar = "#" * int(round(util / 2.5))
        print(f"  {label:<9} {util:>5.1f}% {bar}")
    print("  Each stage's card sits idle while the other stages run, but the")
    print("  hardware stays allocated (and billed) the entire time.")

    shared = scenarios[1]
    overhead_pct = 100.0 * shared["load_overhead"] / shared["makespan"]
    print(f"\nShared-GPU swap overhead: {shared['load_overhead']:.1f}s of weight loading "
          f"({overhead_pct:.1f}% of the run), {shared['loads']} loads, "
          f"{shared['evictions']} LRU evictions.")
    print("  Bigger waves amortize swaps; more memory (try --gpu-mem 24) removes them.")

    # --------------------------- batching policy comparison (reranker stream)
    cfg = CATALOG["bge-reranker"]
    stream = [
        Request(cfg.alias, {}, units, submitted_at=float(c["claim_id"]))
        for c in claims
        for units in stage_units(c, 2)
    ]
    naive = padding_report(fixed_count_batches(stream, cfg, batch_size=16))
    aware = padding_report(cost_aware_batches(stream, cfg))
    print("\n" + "=" * 76)
    print(f"BATCHING POLICY  -  {len(stream)} rerank pairs of varying length")
    print("=" * 76)
    print(f"{'policy':<28}{'batches':>8}{'actual units':>14}{'padded units':>14}{'waste':>8}")
    print("-" * 72)
    print(f"{'fixed count (16/batch)':<28}{naive['batches']:>8}{naive['actual_units']:>14}"
          f"{naive['padded_units']:>14}{naive['waste_pct']:>7.1f}%")
    print(f"{'cost-aware (by units)':<28}{aware['batches']:>8}{aware['actual_units']:>14}"
          f"{aware['padded_units']:>14}{aware['waste_pct']:>7.1f}%")
    saved = naive["padded_units"] - aware["padded_units"]
    pct = 100.0 * saved / naive["padded_units"] if naive["padded_units"] else 0.0
    print(f"\nGrouping requests by estimated compute cost instead of request count")
    print(f"removes {saved} padded units ({pct:.1f}% of the naive GPU work) on this stream.")
