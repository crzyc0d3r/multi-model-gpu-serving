"""mmserve: a CPU-runnable simulation of a shared multi-model inference engine.

Five small specialized models (document parser, entity extractor, reranker,
zero-shot detector, generator) are served behind one API on one simulated GPU,
with on-demand loading, LRU eviction, a shared request queue, and cost-aware
batching.
"""

__version__ = "0.1.0"

from .catalog import CATALOG, ServingConfig, lookup
from .client import EngineClient, Item
from .engine import InferenceEngine

__all__ = [
    "CATALOG",
    "ServingConfig",
    "lookup",
    "EngineClient",
    "Item",
    "InferenceEngine",
]
