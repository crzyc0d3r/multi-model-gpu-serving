"""Client for the engine: every stage of the pipeline goes through one object.

Two transports, one interface:

- offline demo mode (default): an in-process InferenceEngine, no server, no
  network, no external services.  This is what `python main.py demo` uses.
- HTTP mode: point the client at a running server (`python main.py serve`)
  with EngineClient("http://localhost:8080") or the MMSERVE_URL env var.

No matter which model a call hits underneath, it goes through this one client
and its three primitives: extract, score, generate.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any

from .engine import InferenceEngine


@dataclass
class Item:
    """One unit of input: text, an image (structured stand-in), or both."""

    text: str | None = None
    image: dict | None = None
    item_id: str | None = None
    doc_name: str | None = None

    def to_payload(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


class EngineClient:
    def __init__(self, base_url: str | None = None, gpu_mem_gb: float | None = None) -> None:
        base_url = base_url or os.environ.get("MMSERVE_URL") or "local"
        if base_url in ("local", "offline"):
            self.base_url = None
            self.engine: InferenceEngine | None = InferenceEngine(gpu_mem_gb=gpu_mem_gb)
        else:
            self.base_url = base_url.rstrip("/")
            self.engine = None

    # ---------------------------------------------------------- helpers
    @staticmethod
    def _items(items: Item | list[Item]) -> list[dict]:
        if isinstance(items, Item):
            items = [items]
        return [i.to_payload() for i in items]

    def _post(self, path: str, body: dict) -> dict:
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode())

    def _get(self, path: str) -> str:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=10) as resp:
            return resp.read().decode()

    # ------------------------------------------------------- primitives
    def extract(self, model: str, items: Item | list[Item], **params: Any) -> list[dict]:
        payloads = self._items(items)
        if self.engine:
            return self.engine.extract(model, payloads, **params)
        return self._post("/extract", {"model": model, "items": payloads, "params": params})["result"]

    def score(self, model: str, query: Item, candidates: list[Item]) -> dict:
        q = query.to_payload()
        cands = self._items(candidates)
        if self.engine:
            return self.engine.score(model, q, cands)
        return self._post("/score", {"model": model, "query": q, "candidates": cands})["result"]

    def generate(
        self,
        model: str,
        prompt: str,
        max_new_tokens: int = 512,
        json_schema: dict | None = None,
    ) -> dict:
        if self.engine:
            return self.engine.generate(model, prompt, max_new_tokens=max_new_tokens, json_schema=json_schema)
        body = {
            "model": model,
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "json_schema": json_schema,
        }
        return self._post("/generate", body)["result"]

    # ----------------------------------------------------------- status
    def readyz(self) -> str:
        if self.engine:
            return "ok"
        return self._get("/readyz").strip()

    def stats(self) -> dict:
        if self.engine:
            return self.engine.stats()
        return json.loads(self._get("/stats"))

    def events(self) -> list[str]:
        if self.engine:
            return list(self.engine.events)
        return json.loads(self._get("/events"))
