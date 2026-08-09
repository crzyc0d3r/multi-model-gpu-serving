"""The flood-insurance claim review pipeline: five models, three primitives.

Stage  Task                              Model           Primitive
1      documents -> clean markdown       docling         extract
2      markdown -> claim identity        gliner2         extract
3      policy chunks -> ranked passages  bge-reranker    score
4      damage photo -> detections        grounding-dino  extract
5      everything -> final review JSON   qwen3.5         generate

A single claim moves through these stages sequentially.  Every stage goes
through the same client and the same serving layer, no matter which model it
hits.  Stage 3 prefilters chunks by keyword overlap before reranking, because
every chunk a cross-encoder evaluates costs a full forward pass.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .client import EngineClient, Item

POLICY_QUERY = "When must the signed proof of loss be submitted after a flood loss?"
PREFILTER_TERMS = ["proof of loss", "signed", "60 days"]
DAMAGE_LABELS = [
    "standing water",
    "flooded room",
    "water line stain",
    "warped flooring",
    "damaged furniture",
]

REVIEW_SCHEMA = {
    "type": "object",
    "required": [
        "claim_summary",
        "policyholder",
        "policy_number",
        "date_of_loss",
        "claimed_amount",
        "damage_evidence",
        "policy_basis",
        "deadline_check",
        "amounts_consistent",
        "missing_items",
        "recommendation",
    ],
    "properties": {
        "claim_summary": {"type": "string"},
        "policyholder": {"type": "string"},
        "policy_number": {"type": "string"},
        "date_of_loss": {"type": "string"},
        "claimed_amount": {"type": "string"},
        "damage_evidence": {"type": "array"},
        "policy_basis": {"type": "string"},
        "deadline_check": {"type": "object"},
        "amounts_consistent": {"type": "boolean"},
        "missing_items": {"type": "array"},
        "recommendation": {"type": "string"},
    },
}


# ------------------------------------------------------------------ helpers
def chunk_policy(markdown: str) -> list[dict]:
    """Split the parsed policy into section-level chunks."""
    chunks: list[dict] = []
    current_lines: list[str] = []
    current_id = "preamble"
    for line in markdown.splitlines():
        m = re.match(r"^##\s+Section\s+(\d+)", line, re.I)
        if m:
            if current_lines and any(l.strip() for l in current_lines):
                chunks.append({"id": current_id, "text": " ".join(" ".join(current_lines).split())})
            current_id = f"sec-{m.group(1)}"
            current_lines = [re.sub(r"^##\s+", "", line)]
        else:
            current_lines.append(line)
    if current_lines and any(l.strip() for l in current_lines):
        chunks.append({"id": current_id, "text": " ".join(" ".join(current_lines).split())})
    return [c for c in chunks if len(c["text"].split()) > 5]


def keyword_prefilter(chunks: list[dict], terms: list[str], keep: int = 4) -> list[dict]:
    """Cheap lexical filter so only the strongest candidates hit the reranker."""
    words = {w for t in terms for w in t.lower().split()}
    scored = []
    for chunk in chunks:
        low = chunk["text"].lower()
        hits = sum(low.count(w) for w in words)
        hits += sum(3 for t in terms if t.lower() in low)  # full-phrase bonus
        if hits > 0:
            scored.append((hits, chunk))
    scored.sort(key=lambda pair: -pair[0])
    return [chunk for _hits, chunk in scored[:keep]]


def build_review_prompt(
    fields: dict[str, tuple[str, float]],
    passages: list[tuple[int, float, str]],
    detections: list[dict],
) -> str:
    lines = [
        "You are an insurance claim reviewer. Using only the context below, write",
        "the final claim review as JSON conforming to the provided schema.",
        "Apply the policy's proof-of-loss deadline rule when checking timeliness.",
        "",
        "## CLAIM FIELDS",
    ]
    for label, (value, score) in fields.items():
        lines.append(f"- {label}: {value}  (score {score:.2f})")
    lines.append("")
    lines.append("## POLICY PASSAGES")
    for rank, logit, text in passages:
        lines.append(f'- [rank {rank} | logit {logit}] "{text}"')
    lines.append("")
    lines.append("## DAMAGE DETECTIONS")
    for det in detections:
        lines.append(f"- detected: {det['label']} (score {det['score']}) box={det['box']}")
    return "\n".join(lines)


# --------------------------------------------------------------------- demo
def run_claim_review(client: EngineClient, data_dir: Path, artifacts_dir: Path | None = None) -> dict:
    docs = {
        "proof_of_loss": (data_dir / "proof_of_loss.txt").read_text(encoding="utf-8"),
        "repair_estimate": (data_dir / "repair_estimate.txt").read_text(encoding="utf-8"),
        "insurance_policy": (data_dir / "insurance_policy.txt").read_text(encoding="utf-8"),
    }
    photo = json.loads((data_dir / "damage_photo.json").read_text(encoding="utf-8"))

    print("=" * 76)
    print("CLAIM REVIEW PIPELINE  -  five models, three primitives, one serving layer")
    print("=" * 76)
    print(f"server ready: {client.readyz()}\n")

    # ---- Stage 1: parse every document to markdown (extract / docling)
    print("Stage 1/5  extract  docling         parse 3 documents to clean markdown")
    parsed = client.extract(
        "docling",
        [Item(text=text, doc_name=name) for name, text in docs.items()],
    )
    markdown = {p["doc_name"]: p["markdown"] for p in parsed}
    for p in parsed:
        print(f"    {p['doc_name']:<18} -> {p['pages']} page(s), {len(p['markdown'].splitlines())} markdown lines")
    preview = "\n".join(markdown["proof_of_loss"].splitlines()[:6])
    print("    preview:\n" + "\n".join("      " + l for l in preview.splitlines()) + "\n")

    # ---- Stage 2: pull the claim identity (extract / gliner2)
    print("Stage 2/5  extract  gliner2         zero-shot entity extraction, labels at request time")
    pol_labels = ["policyholder name", "policy number", "date of loss", "property address",
                  "claimed amount", "date signed"]
    est_labels = ["repair estimate total", "inspection date"]
    ner_results = client.extract(
        "gliner2",
        [
            Item(text=markdown["proof_of_loss"], item_id="proof_of_loss"),
            Item(text=markdown["repair_estimate"], item_id="repair_estimate"),
        ],
        labels=pol_labels + est_labels,
        threshold=0.5,
    )
    entities: dict[str, tuple[str, float]] = {}
    for result in ner_results:
        for ent in result["entities"]:
            key = ent["label"]
            if key not in entities or ent["score"] > entities[key][1]:
                entities[key] = (ent["text"], ent["score"])
    for label in pol_labels + est_labels:
        if label in entities:
            value, score = entities[label]
            print(f"    {label:<22} {value:<44} score {score:.2f}")
    print()

    # ---- Stage 3: find the policy language (keyword prefilter -> score / bge-reranker)
    print("Stage 3/5  score    bge-reranker    keyword prefilter, then cross-encoder rerank")
    chunks = chunk_policy(markdown["insurance_policy"])
    candidates = keyword_prefilter(chunks, PREFILTER_TERMS, keep=4)
    print(f"    query: {POLICY_QUERY!r}")
    print(f"    prefilter: {len(chunks)} chunks -> {len(candidates)} candidates "
          f"(terms: {', '.join(PREFILTER_TERMS)})")
    scores = client.score(
        "bge-reranker",
        Item(text=POLICY_QUERY),
        [Item(text=c["text"], item_id=c["id"]) for c in candidates],
    )
    by_id = {c["id"]: c["text"] for c in candidates}
    passages = []
    for s in scores["scores"]:
        passages.append((s["rank"], s["score"], by_id[s["item_id"]]))
        marker = "<- best match" if s["rank"] == 0 else ""
        print(f"    rank {s['rank']}  logit {s['score']:>8.3f}  {s['item_id']:<8} {marker}")
    print("    (cross-encoder logits: relative order matters, not the absolute value)\n")

    # ---- Stage 4: read the damage photo (extract / grounding-dino)
    print("Stage 4/5  extract  grounding-dino  zero-shot detection, text labels vs the photo")
    det_result = client.extract(
        "grounding-dino",
        Item(image=photo),
        labels=DAMAGE_LABELS,
        box_threshold=0.35,
    )[0]
    detections = det_result["detections"]
    for det in detections:
        print(f"    {det['label']:<18} score {det['score']:.2f}  box={det['box']}")
    print()

    # ---- Stage 5: write the review (generate / qwen3.5, schema-locked)
    print("Stage 5/5  generate qwen3.5         compose the final review, locked to a JSON schema")
    prompt_fields = {label: entities[label] for label in
                     ["policyholder name", "policy number", "date of loss",
                      "property address", "claimed amount"] if label in entities}
    if "date signed" in entities:
        prompt_fields["proof of loss signed"] = entities["date signed"]
    if "repair estimate total" in entities:
        prompt_fields["repair estimate total"] = entities["repair estimate total"]
    prompt = build_review_prompt(prompt_fields, passages[:2], detections)
    gen = client.generate("qwen3.5", prompt, max_new_tokens=512, json_schema=REVIEW_SCHEMA)
    review = json.loads(gen["text"])
    print("    " + "\n    ".join(gen["text"].splitlines()))
    print(f"\n    usage: {gen['usage']}\n")

    # ---- Serving-layer view of what just happened
    print("=" * 76)
    print("WHAT THE SERVING LAYER DID (event log)")
    print("=" * 76)
    for event in client.events():
        print("  " + event)
    stats = client.stats()
    gpu = stats["gpu"]
    print("\nSUMMARY")
    print(f"  simulated GPU        {gpu['name']}: {gpu['mem_used_gb']:.1f}/{gpu['mem_total_gb']:.1f} GB resident at end")
    print(f"  resident models      {', '.join(stats['resident_models']) or '-'}")
    print(f"  model loads          {stats['loads']}   evictions (LRU): {stats['evictions']}")
    print(f"  requests served      {stats['requests_served']} across 5 models via 3 primitives")
    batching = stats["batching"]
    print(f"  batching             {batching['batches']} batches, padding waste {batching['waste_pct']}% "
          f"({batching['wasted_units']} of {batching['padded_units']} padded units)")
    print(f"  virtual GPU time     {stats['virtual_time_s']}s "
          f"(compute {gpu['busy_compute_s']}s, weight loading {gpu['busy_load_s']}s)")
    print("  one GPU served all five models; nothing needed a dedicated card.")

    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        out_path = artifacts_dir / "claim_review.json"
        out_path.write_text(json.dumps({"review": review, "usage": gen["usage"]}, indent=2), encoding="utf-8")
        print(f"\nreview written to {out_path}")
    return review
