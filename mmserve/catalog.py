"""Model catalog: models ship with their serving configuration.

A production serving layer needs to know how each supported model should run
instead of making you tune every model from scratch.  Each catalog entry
packages a model with the settings the engine needs to serve it: memory
footprint, cold-load overhead, the unit its compute cost is measured in, the
per-unit cost, and batching limits.  Adding or swapping a model is a catalog
entry, not a new serving stack.

The real engines this simulates keep 100+ entries; this catalog carries the
five models used by the insurance-claim pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ServingConfig:
    """Everything the serving layer needs to know to run one model."""

    alias: str            # short catalog name used in code and logs
    model_id: str         # upstream-style model identifier
    family: str           # what kind of model this is
    primitive: str        # which API primitive serves it: extract | score | generate
    mem_gb: float         # GPU memory footprint once loaded
    cold_load_s: float    # one-time init overhead when the model is loaded
    unit: str             # unit of compute cost: page | token | pair-token | image
    unit_cost_ms: float   # simulated GPU milliseconds per unit (prefill for generators)
    decode_cost_ms: float # generators only: milliseconds per generated token
    max_batch_units: int  # max padded units the engine packs into one batch
    precision: str
    notes: str


_ENTRIES = [
    ServingConfig(
        alias="docling",
        model_id="ds4sd/docling-layout-parser",
        family="document-parser",
        primitive="extract",
        mem_gb=0.9,
        cold_load_s=2.0,
        unit="page",
        unit_cost_ms=350.0,
        decode_cost_ms=0.0,
        max_batch_units=8,
        precision="fp16",
        notes="Turns PDFs and structured documents into clean markdown, keeping tables intact.",
    ),
    ServingConfig(
        alias="gliner2",
        model_id="urchade/gliner_multi-v2.1",
        family="ner-extractor",
        primitive="extract",
        mem_gb=1.1,
        cold_load_s=2.5,
        unit="token",
        unit_cost_ms=0.09,
        decode_cost_ms=0.0,
        max_batch_units=8192,
        precision="fp16",
        notes="Zero-shot named entity extraction: labels are supplied at request time.",
    ),
    ServingConfig(
        alias="bge-reranker",
        model_id="BAAI/bge-reranker-base",
        family="cross-encoder",
        primitive="score",
        mem_gb=2.2,
        cold_load_s=3.0,
        unit="pair-token",
        unit_cost_ms=0.12,
        decode_cost_ms=0.0,
        max_batch_units=4096,
        precision="fp16",
        notes="Reads query and candidate together; every pair costs a full forward pass.",
    ),
    ServingConfig(
        alias="grounding-dino",
        model_id="IDEA-Research/grounding-dino-base",
        family="zero-shot-detector",
        primitive="extract",
        mem_gb=1.8,
        cold_load_s=4.0,
        unit="image",
        unit_cost_ms=420.0,
        decode_cost_ms=0.0,
        max_batch_units=4,
        precision="fp16",
        notes="Open-vocabulary object detection: text labels are matched against the image at request time.",
    ),
    ServingConfig(
        alias="qwen3.5",
        model_id="Qwen/Qwen3.5-4B-Instruct",
        family="generator",
        primitive="generate",
        mem_gb=8.5,
        cold_load_s=7.0,
        unit="token",
        unit_cost_ms=0.35,
        decode_cost_ms=9.0,
        max_batch_units=16384,
        precision="fp16",
        notes="Instruction-tuned generator; output can be locked to a JSON schema.",
    ),
]

CATALOG: dict[str, ServingConfig] = {e.alias: e for e in _ENTRIES}
_BY_MODEL_ID: dict[str, ServingConfig] = {e.model_id: e for e in _ENTRIES}


def lookup(name: str) -> ServingConfig:
    """Resolve a catalog alias or an upstream-style model id to its config."""
    if name in CATALOG:
        return CATALOG[name]
    if name in _BY_MODEL_ID:
        return _BY_MODEL_ID[name]
    known = ", ".join(sorted(CATALOG))
    raise KeyError(
        f"model {name!r} is not in the catalog. Known models: {known}. "
        "Reference a model by name and the engine loads it with settings known to work."
    )


def total_footprint_gb() -> float:
    return round(sum(e.mem_gb for e in _ENTRIES), 2)
