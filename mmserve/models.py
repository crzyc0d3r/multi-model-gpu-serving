"""CPU stand-ins for the five specialized models served by the engine.

There is no GPU in this project, so each model family is recreated as a small
deterministic implementation that produces the same *shape* of output as the
real thing:

- document parser  (docling-style)        -> clean markdown, tables kept
- entity extractor (GLiNER-style)         -> label-driven zero-shot entities
- cross-encoder    (bge-reranker-style)   -> relevance logits, rank order
- zero-shot detector (Grounding-DINO-style) -> boxes + scores for text labels
- generator        (Qwen-style)           -> schema-locked JSON with token usage

The point of the project is the serving layer around these models (loading,
eviction, queueing, batching), not the weights themselves.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import re
from typing import Any

import numpy as np

from .catalog import ServingConfig

_STOPWORDS = {"of", "the", "a", "an", "in", "on", "for", "to", "and"}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in _STOPWORDS]


def _hashed_bow(tokens: list[str], dim: int = 256) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float64)
    for tok in tokens:
        vec[hash(tok) % dim] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class BaseModel:
    """A loaded model instance. run() consumes a batch of payload dicts."""

    def __init__(self, cfg: ServingConfig) -> None:
        self.cfg = cfg

    def run(self, payloads: list[dict]) -> list[dict]:
        raise NotImplementedError


# --------------------------------------------------------------------------
# 1. Document parser (docling-style): raw document text -> clean markdown
# --------------------------------------------------------------------------
class DocumentParser(BaseModel):
    """Turns raw extracted document text into structured markdown."""

    def run(self, payloads: list[dict]) -> list[dict]:
        return [self._parse(p) for p in payloads]

    def _parse(self, payload: dict) -> dict:
        text = payload["text"]
        lines = text.splitlines()
        out: list[str] = []
        i = 0
        while i < len(lines):
            line = lines[i].rstrip()
            stripped = line.strip()
            if not stripped:
                out.append("")
                i += 1
                continue
            if re.fullmatch(r"-{3,}\s*PAGE\s+BREAK\s*-{3,}", stripped, re.I):
                out.append("---")
                i += 1
                continue
            # Table block: two or more consecutive lines with multi-space columns.
            if self._is_table_row(stripped) and i + 1 < len(lines) and self._is_table_row(lines[i + 1].strip()):
                block = []
                while i < len(lines) and self._is_table_row(lines[i].strip()):
                    block.append(self._split_row(lines[i].strip()))
                    i += 1
                width = max(len(r) for r in block)
                block = [r + [""] * (width - len(r)) for r in block]
                out.append("| " + " | ".join(block[0]) + " |")
                out.append("|" + "---|" * width)
                for row in block[1:]:
                    out.append("| " + " | ".join(row) + " |")
                continue
            if re.match(r"^(Section|SECTION|Article|ARTICLE)\s+\d+", stripped):
                out.append("## " + stripped)
            elif self._is_heading(stripped):
                out.append("# " + stripped)
            else:
                m = re.match(r"^([A-Za-z][A-Za-z0-9 ./#()'-]{0,44}?):\s+(.+)$", stripped)
                if m:
                    out.append(f"**{m.group(1).strip()}:** {m.group(2).strip()}")
                else:
                    out.append(stripped)
            i += 1
        markdown = "\n".join(out).strip() + "\n"
        pages = max(1, math.ceil(len(text) / 1800))
        return {"doc_name": payload.get("doc_name", "document"), "markdown": markdown, "pages": pages}

    @staticmethod
    def _is_heading(line: str) -> bool:
        letters = re.sub(r"[^A-Za-z]", "", line)
        return bool(letters) and len(line) < 70 and letters.isupper() and len(letters) >= 3

    @staticmethod
    def _is_table_row(line: str) -> bool:
        return bool(line) and len(re.split(r"\s{2,}", line)) >= 3

    @staticmethod
    def _split_row(line: str) -> list[str]:
        return [c.strip() for c in re.split(r"\s{2,}", line) if c.strip()]


# --------------------------------------------------------------------------
# 2. Entity extractor (GLiNER-style): labels supplied at request time
# --------------------------------------------------------------------------
class EntityExtractor(BaseModel):
    """Zero-shot NER stand-in: finds values for arbitrary labels in text."""

    def run(self, payloads: list[dict]) -> list[dict]:
        return [self._extract(p) for p in payloads]

    def _extract(self, payload: dict) -> dict:
        text: str = payload["text"]
        labels: list[str] = payload["labels"]
        threshold: float = payload.get("threshold", 0.5)
        entities: list[dict] = []
        pairs = self._key_value_pairs(text)
        for label in labels:
            best = None
            ltoks = [self._stem(t) for t in content_tokens(label)]
            for key, value, start in pairs:
                ktoks = {self._stem(t) for t in content_tokens(key)}
                if not ltoks:
                    continue
                hit = sum(1.0 if t in ktoks else (0.5 if self._partial(t, ktoks) else 0.0) for t in ltoks)
                overlap = hit / len(ltoks)
                if overlap < 0.5:
                    continue
                score = 0.5 + 0.49 * overlap
                score *= self._type_factor(label, value)
                if score >= threshold and (best is None or score > best["score"]):
                    best = {"text": value, "label": label, "score": round(min(score, 0.99), 3), "start": start}
            if best:
                entities.append(best)
        entities.sort(key=lambda e: -e["score"])
        return {"entities": entities}

    @staticmethod
    def _stem(tok: str) -> str:
        return tok[:-1] if tok.endswith("s") and len(tok) > 3 else tok

    @staticmethod
    def _partial(tok: str, ktoks: set[str]) -> bool:
        return any(len(tok) >= 4 and (tok in k or k in tok) for k in ktoks)

    @staticmethod
    def _key_value_pairs(text: str) -> list[tuple[str, str, int]]:
        pairs = []
        offset = 0
        for line in text.splitlines(keepends=True):
            stripped = line.strip().strip("|").strip()
            m = re.match(r"^[-*]?\s*\**([A-Za-z][A-Za-z0-9 ./#()'-]{0,44}?)\**\s*:\**\s*(.+)$", stripped)
            if m:
                value = m.group(2).strip().strip("*").strip()
                pairs.append((m.group(1).strip(), value, offset))
            offset += len(line)
        return pairs

    @staticmethod
    def _type_factor(label: str, value: str) -> float:
        low = label.lower()
        if "date" in low:
            return 1.0 if re.search(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}", value) else 0.45
        if any(w in low for w in ("amount", "total", "cost", "value")):
            return 1.0 if re.search(r"\$\s?[\d,]+(\.\d{2})?", value) else 0.45
        if "number" in low or "id" in low:
            return 1.0 if re.search(r"[A-Z]{2,5}-?\d|\d{4,}", value) else 0.45
        if "address" in low:
            return 1.0 if re.search(r"\d+.+(Drive|Dr|Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Blvd)", value, re.I) else 0.6
        return 0.95


# --------------------------------------------------------------------------
# 3. Cross-encoder (bge-reranker-style): one logit per (query, candidate)
# --------------------------------------------------------------------------
class CrossEncoderReranker(BaseModel):
    """Reads query and candidate together, outputs a relevance logit.

    Logits are what a real cross-encoder returns: the absolute numbers do not
    mean much on their own; the rank order is what matters.
    """

    def run(self, payloads: list[dict]) -> list[dict]:
        return [self._score_pair(p) for p in payloads]

    def _score_pair(self, payload: dict) -> dict:
        query, cand = payload["query"], payload["candidate"]
        qtoks, ctoks = content_tokens(query), content_tokens(cand)
        cset = set(ctoks)
        weights = {t: float(len(t)) for t in set(qtoks)}
        total = sum(weights.values()) or 1.0
        covered = sum(w for t, w in weights.items() if t in cset)
        coverage = covered / total
        cosine = float(np.dot(_hashed_bow(qtoks), _hashed_bow(ctoks)))
        logit = -11.0 + 10.0 * coverage + 4.0 * cosine
        return {"item_id": payload.get("item_id", ""), "score": round(logit, 3)}


# --------------------------------------------------------------------------
# 4. Zero-shot detector (Grounding-DINO-style): text labels vs image regions
# --------------------------------------------------------------------------
class ZeroShotDetector(BaseModel):
    """Open-vocabulary detection stand-in.

    The "image" is a structured description (regions with descriptive tags and
    pixel boxes) standing in for raw pixels.  Labels arrive with the request,
    never at training time, and are matched against region descriptors.
    """

    def run(self, payloads: list[dict]) -> list[dict]:
        return [self._detect(p) for p in payloads]

    def _detect(self, payload: dict) -> dict:
        image: dict = payload["image"]
        labels: list[str] = payload["labels"]
        threshold: float = payload.get("box_threshold", 0.35)
        detections = []
        for label in labels:
            lwords = content_tokens(label)
            best_score, best_box = 0.0, None
            for region in image.get("regions", []):
                tag_words = set()
                for tag in region.get("tags", []):
                    tag_words.update(content_tokens(tag))
                if not lwords or not tag_words:
                    continue
                sims = np.array([self._word_sim(w, tag_words) for w in lwords])
                score = 0.25 + 0.7 * float(sims.mean())
                if score > best_score:
                    best_score, best_box = score, region["box"]
            if best_box is not None and best_score >= threshold:
                detections.append({"label": label, "score": round(min(best_score, 0.99), 3), "box": best_box})
        detections.sort(key=lambda d: -d["score"])
        return {"detections": detections, "image_size": [image.get("width"), image.get("height")]}

    @staticmethod
    def _word_sim(word: str, tag_words: set[str]) -> float:
        if word in tag_words:
            return 1.0
        if len(word) >= 4 and any(word in t or t in word for t in tag_words):
            return 0.7
        return 0.0


# --------------------------------------------------------------------------
# 5. Generator (Qwen-style): free text in, schema-locked JSON out
# --------------------------------------------------------------------------
class ClaimReviewGenerator(BaseModel):
    """Scripted small-LM stand-in that composes the final claim review.

    It reads the structured context blocks the pipeline places in the prompt,
    applies the policy deadline rule it finds there (signed proof of loss
    within 60 days), and emits JSON conforming to the requested schema, plus
    token usage like a real generation endpoint.
    """

    def run(self, payloads: list[dict]) -> list[dict]:
        return [self._generate(p) for p in payloads]

    def _generate(self, payload: dict) -> dict:
        prompt: str = payload["prompt"]
        schema: dict | None = payload.get("json_schema")
        max_new_tokens: int = payload.get("max_new_tokens", 512)

        fields = dict(re.findall(r"^- ([a-z][a-z ]+): (.+?)(?:  \(score [\d.]+\))?$", prompt, re.M))
        passages = re.findall(r'^- \[rank (\d+) \| logit (-?[\d.]+)\] "(.+)"$', prompt, re.M)
        detections = re.findall(r"^- detected: (.+?) \(score ([\d.]+)\)", prompt, re.M)

        date_of_loss = self._parse_date(fields.get("date of loss", ""))
        signed_date = self._parse_date(fields.get("proof of loss signed", ""))
        days = (signed_date - date_of_loss).days if date_of_loss and signed_date else None
        deadline_met = days is not None and 0 <= days <= 60

        claimed = self._parse_amount(fields.get("claimed amount", ""))
        estimate = self._parse_amount(fields.get("repair estimate total", ""))
        amounts_match = claimed is not None and estimate is not None and abs(claimed - estimate) < 0.01

        flood_evidence = [d for d, _s in detections]
        corroborated = any(
            k in " ".join(flood_evidence).lower() for k in ("water", "flood")
        )

        missing: list[str] = []
        if not deadline_met:
            missing.append("signed proof of loss within the 60-day window")
        if not amounts_match:
            missing.append("reconciliation of claimed amount vs repair estimate")
        if not corroborated:
            missing.append("photographic evidence of flood damage")

        if deadline_met and corroborated and amounts_match:
            recommendation = "approve_pending_adjuster_verification"
        elif missing:
            recommendation = "request_missing_documents"
        else:
            recommendation = "refer_to_manual_review"

        top_passage = passages[0][2] if passages else ""
        review = {
            "claim_summary": (
                f"Flood loss reported by {fields.get('policyholder name', 'the policyholder')} "
                f"at {fields.get('property address', 'the insured property')} on "
                f"{fields.get('date of loss', 'an unstated date')}."
            ),
            "policyholder": fields.get("policyholder name", ""),
            "policy_number": fields.get("policy number", ""),
            "date_of_loss": fields.get("date of loss", ""),
            "claimed_amount": fields.get("claimed amount", ""),
            "damage_evidence": [
                {"finding": d, "confidence": float(s)} for d, s in detections
            ],
            "policy_basis": top_passage,
            "deadline_check": {
                "rule": "signed and sworn proof of loss due within 60 days of the loss",
                "days_elapsed": days if days is not None else -1,
                "met": deadline_met,
            },
            "amounts_consistent": amounts_match,
            "missing_items": missing,
            "recommendation": recommendation,
        }
        if schema:
            review = _conform_to_schema(review, schema)

        text = json.dumps(review, indent=2)
        completion_tokens = len(text.split())
        if completion_tokens > max_new_tokens and len(top_passage.split()) > 12:
            review["policy_basis"] = " ".join(top_passage.split()[:12]) + " ..."
            text = json.dumps(review, indent=2)
            completion_tokens = len(text.split())
        prompt_tokens = len(prompt.split())
        return {
            "text": text,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    @staticmethod
    def _parse_date(value: str):
        m = re.search(r"\d{4}-\d{2}-\d{2}", value)
        return _dt.date.fromisoformat(m.group(0)) if m else None

    @staticmethod
    def _parse_amount(value: str):
        m = re.search(r"\$\s?([\d,]+(?:\.\d{2})?)", value)
        return float(m.group(1).replace(",", "")) if m else None


def _conform_to_schema(obj: dict, schema: dict) -> dict:
    """Minimal JSON-schema enforcement: required keys exist with sane types."""
    defaults = {"string": "", "number": 0, "integer": 0, "boolean": False, "array": [], "object": {}}
    props: dict[str, Any] = schema.get("properties", {})
    out = {}
    for key in props:
        if key in obj:
            out[key] = obj[key]
        elif key in schema.get("required", []):
            out[key] = defaults.get(props[key].get("type", "string"), "")
    for key, val in obj.items():  # keep extras the schema did not mention
        out.setdefault(key, val)
    return out


def build_model(cfg: ServingConfig) -> BaseModel:
    family_map = {
        "document-parser": DocumentParser,
        "ner-extractor": EntityExtractor,
        "cross-encoder": CrossEncoderReranker,
        "zero-shot-detector": ZeroShotDetector,
        "generator": ClaimReviewGenerator,
    }
    try:
        return family_map[cfg.family](cfg)
    except KeyError:
        raise ValueError(f"no implementation for model family {cfg.family!r}")
