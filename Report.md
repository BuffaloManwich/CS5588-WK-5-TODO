# Week 5 Report — Local RAG & Multimodal Extension

**Scope.** We extended Week4’s local RAG into (a) a stronger text pipeline with rerank + compression and (b) a multimodal variant that indexes VLM captions, keeping all models local and reusing the Week4 Chroma store and dataset.

## Environment & Assets

- **Embed model:** `intfloat/e5-small-v2`
- **LLM (chat):** `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- **VLM (captions):** `Qwen/Qwen2.5-VL-3B-Instruct`
- **Paths:** `HW_RAG_ROOT=/home/manny-buff/projects/capstone/hw-rag`, `RAG_V2_MMROOT=/home/manny-buff/projects/capstone/rag-v2-mm`
- **GPU:** CUDA available; bf16 supported  
(Printed by the shared Week5 setup probe.) :contentReference[oaicite:0]{index=0}

**Vector stores**
- **Text:** auto-discovered Chroma at `hw-rag/chroma_store/e5small` and built as an MMR retriever (k=6, fetch_k=24, λ=0.5). :contentReference[oaicite:1]{index=1}  
- **Captions:** persisted separately under `hw-rag/vecdb/a_imgtokens` (or `chroma_store/captions` fallback), also MMR. **Captioning** used Qwen2.5-VL to produce neutral, action-free bullets for up to 25 images per run; outputs are saved to `THIS_RUN_DIR/captions.(jsonl|csv)`. :contentReference[oaicite:2]{index=2}

## Pipelines

### A) Text-only RAG (Week5-1)
1. **Retrieve (MMR)** from Chroma.  
2. **Rerank (cosine)** with e5 embeddings (prefixing “query:”/“passage:” for e5).  
3. **Context compression**: drop near-dups (sim ≥ 0.88); budget 3,500 chars.  
4. **Generation** via TinyLlama chat template; greedy decode for determinism.  
Validated by the “Top-5 BEFORE/AFTER rerank” probe and recorded to ablation CSV. :contentReference[oaicite:3]{index=3}

### B) Evidence-first (extractive) Variant
Same retrieval + compression, but we first **select sentences as “evidence”** then ask TinyLlama to answer **using ONLY evidence**. This reduces prompt length and slightly improves latency while keeping recall unchanged.

### C) Multimodal (captions) Hybrid (Week5-2)
- **Caption** images with Qwen2.5-VL (neutral, hazard-aware bullets).  
- **Index** captions into a distinct Chroma collection.  
- **HYBRID context:** retrieve **text + caption** hits → merge → **e5 cosine re-rank** → compression → TinyLlama generation.  
Caption discovery and the first 25 captions are logged; hybrid evaluation summarizes quality/latency. :contentReference[oaicite:4]{index=4}

## Quantitative Results (latest runs)

> Deterministic settings; TinyLlama greedy decode. Scores use simple overlap proxies for faithfulness/correctness (strict), hence 0s are expected with a 1.1B model. Retrieval IDs are normalized to “basename:page”.

| Variant                              | Recall@k | Faith | Corr | CtxPrec | Latency (s) | Tokens In | Tokens Out |
|--------------------------------------|---------:|------:|-----:|--------:|------------:|----------:|-----------:|
| **+Rerank+Compression (eval)**       | **1.000**| 0.000 |0.000 | 0.208   | 1.467       | 786       | 256        |
| **+Rerank+Compression+Extractive**   | **1.000**| 0.000 |0.000 | 0.208   | **1.254**   | **372.5** | 216.7      |
| **+Multimodal (captions) (eval)**    | **1.000**| 0.000 |0.000 | 0.208   | 1.296       | 803       | 220        |

- Text pipeline improvements pushed **Recall@k → 1.0** once the new PDFs were embedded (gold ID matching normalized).  
- **CtxPrecision ≈ 0.21** (≈1 of 6 retrieved chunks match gold) indicates room to tighten top-k or use cross-encoders for re-ranking.  
- **Evidence-first** variant cuts prompt length and latency while preserving retrieval quality.

The HYBRID evaluation run and metrics printout are shown in Week5-2’s notebook. :contentReference[oaicite:5]{index=5}

## Packaging & Repro

- We aggregate **all** ablation rows from `hw-rag/runs/*/ablation_results.csv` into a single `week5_ablation_results.csv` and output a submission ZIP containing the eval set, captions, and notebooks. :contentReference[oaicite:6]{index=6}

**To reproduce** (high-level):
1. Run Week5-1 setup → Chroma discovery → rerank+compression validation → gen & eval. :contentReference[oaicite:7]{index=7}  
2. Run Week5-2 shared import → captioner → caption indexer → HYBRID run + eval. :contentReference[oaicite:8]{index=8}  
3. (Optional) Week5-3: guarded “safety first” template for gas/electrical tasks.

## Limitations & Next Steps

- Faithfulness/Correctness remain low under strict overlap proxies with a small local LLM. Concrete next steps:
  - Swap TinyLlama with a 3B–7B chat model w/ better instruction-following.
  - Add a **cross-encoder reranker** (e.g., MiniLM-L6 or bge-reranker) before compression.
  - Use **extractive answering** with quoted spans from sources (guarantees faithfulness).
  - Calibrate overlap thresholds and normalize punctuation/casing in the scorer.
  - Expand the eval set beyond 6 queries (include more multimodal-anchored items).


