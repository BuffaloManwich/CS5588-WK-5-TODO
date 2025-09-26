# CS5588 — Week 5 (Local RAG + Multimodal)

This repo contains three Week5 notebooks that build on Week4’s local RAG:

- **Week5-1-HW.ipynb** — Text RAG with e5 rerank + context compression.
- **Week5-2-HW.ipynb** — Multimodal via Qwen2.5-VL captions + HYBRID retrieval.
- **Week5-3.ipynb** — Guarded, safety-aware answer style (optional).

A small helpers module, **`week5_shared.py`**, centralizes embeddings, reranker, compression, and TinyLlama chat.

## Requirements

- Python 3.11 + CUDA GPU recommended
- `torch`, `transformers`, `sentence-transformers`, `langchain-chroma`, `langchain-core`, `pandas`, `Pillow`
- Local models (downloaded at first use):
  - `intfloat/e5-small-v2`
  - `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
  - `Qwen/Qwen2.5-VL-3B-Instruct`

## Project Layout (essential)

hw-rag/
    data/ # PDFs, images (not checked in)
    chroma_store/ # Week4 Chroma (not checked in)
    runs/ # Per-run outputs (only CSV/ZIP artifacts copied)
rag-v2-mm/
    Week5-1-HW.ipynb
    Week5-2-HW.ipynb
    Week5-3.ipynb
    week5_shared.py
    eval_queries_local.csv
    Report.md
    README.md
artifacts/
    week5_ablation_results.csv
    week5_submission_YYYYMMDD-HHMMSS.zip # optional, included for grading
    
## How to Run

1. **Week5-1 (Text RAG)**
   - Run the “Setup & Paths” cell to print the probe (models/paths/GPU).
   - Run “Chroma Auto-Discovery” to attach the existing vector store.
   - Run “Rerank + Context Compression” (prints BEFORE/AFTER and logs ablation).
   - Run “Answer Generation” and the **Eval** cell to write metrics to CSV.

2. **Week5-2 (Multimodal)**
   - Import `week5_shared` using the same model IDs.
   - Run **captioner** (Qwen2.5-VL) → writes `captions.jsonl/csv`.
   - Run **caption indexer** → builds a separate Chroma for captions.
   - Run **HYBRID** generation + **HYBRID eval**; results are appended to ablation CSV.

3. **Week5-3 (Optional)**
   - Use the guarded “safety check” cell for gas/electrical/appliance topics.

## Artifacts

- `artifacts/week5_ablation_results.csv` — concatenated rows from all runs.
- `eval_queries_local.csv` — the labeled eval set used for Week5.
- `week5_submission_*.zip` — packager output (notebook copies + CSVs).

## .gitignore (recommended)

hw-rag/data/
/hw-rag/models/
/hw-rag/chroma_store/
/hw-rag/vecdb/
/hw-rag/runs//captions.jsonl
/hw-rag/runs//captions.csv
/hw-rag/runs/**/ablation_results.csv


> We copy the **aggregated** ablation CSV to `rag-v2-mm/artifacts/` so results are versioned, without checking in large per-run folders.


