# multi-model-gpu-serving

Serve five specialized models on one GPU: a runnable, CPU-only simulation of the
serving layer that makes small-model pipelines cheap.

Production AI systems are moving from a single large model doing everything to
several smaller models, each doing one job: one parses the document, the next
extracts fields, a third reranks search results, a vision model reads the
image, and a final model handles generation. At the model level that cuts
costs, but the model is only part of the inference bill. You still need GPUs
to run it, memory to keep it loaded, and a serving layer to batch and schedule
requests. With standard tools (a vLLM process here, a TEI process there,
custom servers for the rest) there are only two placements, and neither works
cleanly:

- **A dedicated GPU per model.** A claim moves through the stages
  sequentially, so each card spends most of its time idle, yet stays allocated
  and billed the whole time. Small models use a fraction of an L4's 24 GB.
- **Several serving processes packed on one card.** Each process manages its
  own memory (vLLM's `--gpu-memory-utilization` defaults to `0.9`) without
  knowing what its neighbors use. You partition memory by hand before you know
  the traffic; one OOM can take every co-located model down.

The saving only appears when the models genuinely share GPUs, and that takes a
single engine that can run all of them. This repository implements that
engine's core mechanics as a deterministic simulation you can run on any
laptop, with the architecture and terminology of real multi-model inference
engines such as the open-source
[Superlinked Inference Engine (SIE)](https://github.com/superlinked/sie):

1. **Models load only when they are needed.** First request loads the model;
   when memory gets tight the least recently used model is evicted. The GPU
   becomes a shared pool instead of being welded to one model.
2. **One queue sees all the work.** A gateway publishes every request, for
   every model, into a shared queue; workers pull with a global view instead
   of five processes scheduling blind.
3. **Batching follows compute cost.** Requests are grouped by estimated cost
   (tokens, pages, pairs, images), so short inputs are not padded to the
   length of long ones.
4. **The serving layer scales by configuration.** The same pipeline runs
   against one shared card, or a two-GPU bundle split, without touching the
   pipeline code.
5. **Models come with their serving configuration.** A catalog maps each model
   name to memory footprint, cold-load overhead, cost units, and batch limits;
   adding a model is a catalog entry, not a new serving stack.

On top of that engine, the repo runs a realistic workload end to end: a flood
insurance claim review spanning plain text, formatted documents, and an image,
five models behind three primitives (`extract`, `score`, `generate`), through
one client against one serving layer.

| Stage | Task | Model (CPU stand-in for) | Primitive |
| ----- | ---- | ------------------------ | --------- |
| 1 | Claim form, estimate, and policy to clean markdown | [docling](https://github.com/docling-project/docling) | `extract` |
| 2 | Pull labeled fields (name, policy number, dates) | [GLiNER](https://github.com/urchade/GLiNER) | `extract` |
| 3 | Rerank policy chunks against the deadline question | [bge-reranker](https://github.com/FlagOpen/FlagEmbedding) | `score` |
| 4 | Zero-shot damage detection in the claim photo | [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) | `extract` |
| 5 | Compose the schema-locked claim review | [Qwen](https://github.com/QwenLM/Qwen3) | `generate` |

There is no GPU here and no model weights: each model family is a small
deterministic implementation that produces the same shape of output as the
real thing (markdown, entities with scores, cross-encoder logits, boxes,
schema-valid JSON with token usage). The point is everything around the
models: loading, eviction, queueing, batching, and the economics.

## Code map

| File | Responsibility |
| ---- | -------------- |
| `main.py` | CLI entry point: `demo`, `compare`, `serve`, `catalog` |
| `mmserve/catalog.py` | Model catalog: each model packaged with its serving configuration |
| `mmserve/clock.py` | Virtual clock; all GPU work advances simulated time deterministically |
| `mmserve/gpu.py` | Simulated GPU: memory ledger, busy-time accounting, utilization |
| `mmserve/manager.py` | On-demand model loading and LRU eviction against the memory budget |
| `mmserve/batching.py` | Cost-aware batching vs fixed-count batching; padding-waste accounting |
| `mmserve/queueing.py` | Shared queue and gateway; residency-aware, starvation-safe scheduling |
| `mmserve/models.py` | CPU stand-ins for the five model families (parser, NER, reranker, detector, generator) |
| `mmserve/engine.py` | The engine: ties queue, batcher, manager, and GPU behind `extract` / `score` / `generate` |
| `mmserve/client.py` | One client for every model; offline in-process mode or HTTP mode |
| `mmserve/server.py` | HTTP serving layer on port 8080 with `/readyz` health check |
| `mmserve/pipeline.py` | The five-stage insurance-claim review workflow |
| `mmserve/comparison.py` | Dedicated vs shared vs bundle-split placement economics; batching policy comparison |
| `data/proof_of_loss.txt` | Sample claim: sworn proof-of-loss form (raw document text) |
| `data/repair_estimate.txt` | Sample claim: contractor repair estimate with a line-item table |
| `data/insurance_policy.txt` | Sample claim: flood policy with the 60-day proof-of-loss clause |
| `data/damage_photo.json` | Structured stand-in for the damage photograph (regions + tags) |

## Architecture

```mermaid
flowchart LR
    subgraph Client["EngineClient (one object, three primitives)"]
        E[extract]
        S[score]
        G[generate]
    end

    E --> GW[Gateway]
    S --> GW
    G --> GW
    GW --> Q[Shared queue - one queue sees all the work]
    Q --> SCH[Scheduler - residency-aware pick]
    SCH --> B[Cost-aware batcher - group by compute units]
    B --> MM[Model manager - load on demand, LRU evict]
    MM --> GPU[(Simulated GPU - memory ledger + busy time)]

    subgraph Catalog["Model catalog (serving config per model)"]
        C1[docling]
        C2[gliner2]
        C3[bge-reranker]
        C4[grounding-dino]
        C5[qwen3.5]
    end
    Catalog --> MM
```

## Run it

Requires Python 3.10+ and numpy.

```bash
pip install -r requirements.txt

# Five-stage claim review on one simulated 12 GB GPU (watch the LRU evictions
# when the generator loads); try --gpu-mem 24 to keep all five models resident.
python main.py demo

# The economics: dedicated GPU per model vs one shared GPU vs a two-GPU
# bundle split, plus fixed-count vs cost-aware batching on the same stream.
python main.py compare
python main.py compare --claims 100 --wave 20 --gpu-mem 24

# The model catalog with each model's serving configuration.
python main.py catalog
```

Client/server mode (same pipeline, over HTTP):

```bash
python main.py serve --port 8080          # terminal 1
curl http://localhost:8080/readyz         # expect: ok
python main.py demo --url http://localhost:8080   # terminal 2
```

Configuration is optional and documented in `.env.example` (`MMSERVE_URL`,
`MMSERVE_GPU_MEM_GB`; the `HF_TOKEN` placeholder is only meaningful for real
engines that pull weights from Hugging Face). Everything runs offline.

## What the demo shows

With a 12 GB budget the five models (14.5 GB total) cannot all stay resident.
The event log shows the serving layer working: docling, gliner2, bge-reranker,
and grounding-dino load on first use; when qwen3.5 (8.5 GB) arrives for the
final stage, the three least recently used models are evicted to make room.
Same GPU, five models, no manual memory partitioning.

`compare` replays the same claims under three placements. Dedicated cards sit
mostly idle (the parser's GPU waits while the reranker runs, and vice versa)
yet are billed for the full wall-clock; the shared card turns nearly all held
time into work at the price of swap overhead and latency; the two-GPU bundle
split (parsing/NER/reranking on one card, detection/generation on the other)
is a configuration change, not a redeployment.

## Real-world counterparts

This simulation mirrors the moving parts of production systems; for real
GPU serving see:

- [Superlinked Inference Engine (SIE)](https://github.com/superlinked/sie),
  including its end-to-end
  [insurance claims example](https://github.com/superlinked/sie/tree/main/examples/insurance-claims-agent)
  that this workload follows
- [vLLM](https://github.com/vllm-project/vllm) for LLM serving
- [Text Embeddings Inference (TEI)](https://github.com/huggingface/text-embeddings-inference)
  for embeddings and reranking
- [docling](https://github.com/docling-project/docling),
  [GLiNER](https://github.com/urchade/GLiNER),
  [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO),
  [FlagEmbedding / bge-reranker](https://github.com/FlagOpen/FlagEmbedding),
  and [Qwen](https://github.com/QwenLM/Qwen3) for the model families the
  stand-ins imitate
