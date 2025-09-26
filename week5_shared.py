
# week5_shared.py
# Small, importable helpers shared across Week5 notebooks.
# Functions are pure and accept dependencies (retriever, model IDs) via
# either explicit parameters or a one-time configure() call.

from __future__ import annotations
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import textwrap

# ---- Module-level config (set by configure()) ----
EMBED_MODEL_ID: Optional[str] = None
LLM_MODEL_ID:   Optional[str] = None

def configure(embed_model_id: str, llm_model_id: Optional[str] = None) -> None:
    """
    Set model identifiers for functions that lazy-load models internally.
    """
    global EMBED_MODEL_ID, LLM_MODEL_ID
    EMBED_MODEL_ID = embed_model_id
    LLM_MODEL_ID   = llm_model_id

# ---- Embeddings (e5) ----
_EMBEDDER = None

def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Return L2-normalized embeddings using e5-small-v2 via sentence-transformers.
    Falls back to raw HF if s-BERT not available.
    """
    # very frequent #comments to clarify behavior
    assert EMBED_MODEL_ID, "Call configure(embed_model_id=...) before embed_texts()."
    global _EMBEDDER
    try:
        if _EMBEDDER is None:
            from sentence_transformers import SentenceTransformer
            _EMBEDDER = SentenceTransformer(
                EMBED_MODEL_ID, device="cuda" if _torch_cuda() else "cpu"
            )
        vecs = _EMBEDDER.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)
    except Exception:
        # Fallback to HF mean-pool
        from transformers import AutoTokenizer, AutoModel
        tok = AutoTokenizer.from_pretrained(EMBED_MODEL_ID)
        mdl = AutoModel.from_pretrained(EMBED_MODEL_ID)
        mdl = mdl.to("cuda" if _torch_cuda() else "cpu").eval()
        out = []
        import torch
        for t in texts:
            with torch.no_grad():
                toks = tok(t, return_tensors="pt", truncation=True, max_length=512).to(mdl.device)
                h = mdl(**toks).last_hidden_state.mean(dim=1)
                v = h[0].float().cpu().numpy()
                v = v / (np.linalg.norm(v) + 1e-9)
                out.append(v)
        return np.asarray(out, dtype=np.float32)

def _torch_cuda() -> bool:
    """Internal helper: is CUDA available."""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False

def _cos_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity for [N,D] @ [M,D]^T -> [N,M]."""
    return a @ b.T

# ---- Doc helpers ----
def _doc_text(d: Any) -> str:
    """Extract page_content/text str from LangChain Document or dict."""
    return getattr(d, "page_content", None) or (d.get("page_content") if isinstance(d, dict) else None) \
           or (d.get("text") if isinstance(d, dict) else None) or str(d)

def _doc_id(d: Any) -> str:
    """Return 'source:page' if present; else 'source' or 'doc'."""
    md = getattr(d, "metadata", None) or (d.get("metadata", {}) if isinstance(d, dict) else {})
    src = md.get("source") or md.get("file") or md.get("id") or ""
    pg  = md.get("page") or md.get("page_number") or ""
    return f"{src}:{pg}" if src and pg != "" else (src or "doc")

# ---- Reranker + compression ----
def rerank_by_cosine(query: str, docs: List[Any], top_k: int = 8) -> List[Any]:
    """
    Re-score candidate docs with e5 cosine similarity and keep top_k.
    """
    # e5 prefers "query:" and "passage:" prefixes
    qv = embed_texts([f"query: {query}"])
    texts = [f"passage: {_doc_text(d)}" for d in docs]
    dv = embed_texts(texts)
    sims = _cos_sim(qv, dv)[0]
    pairs = list(zip(docs, sims))
    pairs.sort(key=lambda x: float(x[1]), reverse=True)
    return [d for d, _ in pairs[:top_k]]

def compress_context(docs: List[Any], sim_threshold: float = 0.88, max_chars: int = 3500) -> List[Any]:
    """
    Deduplicate near-identical chunks and trim total characters to budget.
    """
    kept, kept_vecs, kept_texts = [], None, []
    for d in docs:
        t = _doc_text(d)
        if not t: 
            continue
        v = embed_texts([f"passage: {t}"])[0].reshape(1, -1)
        if kept_vecs is None or kept_vecs.size == 0:
            kept.append(d); kept_vecs = v; kept_texts.append(t)
        else:
            sims = _cos_sim(v, kept_vecs)[0]
            if float(np.max(sims)) >= sim_threshold:
                continue
            kept.append(d); kept_vecs = np.vstack([kept_vecs, v]); kept_texts.append(t)
        if sum(len(x) for x in kept_texts) >= max_chars:
            break
    # final trim if just over budget
    total = sum(len(x) for x in kept_texts)
    if total > max_chars:
        out, run = [], 0
        for d, t in zip(kept, kept_texts):
            if run + len(t) > max_chars: break
            out.append(d); run += len(t)
        kept = out
    return kept

# ---- Gather context ----
def gather_context(query: str,
                   retriever: Any,
                   k_initial: int = 12,
                   k_final: int = 8,
                   sim_dup: float = 0.88,
                   budget_chars: int = 3500) -> Tuple[str, List[str], List[Any]]:
    """
    Retrieve → rerank → compress; return (context_text, id_list, docs_kept).
    """
    base = retriever.invoke(query)[:k_initial]  # modern LC API
    rer  = rerank_by_cosine(query, base, top_k=k_final)
    comp = compress_context(rer, sim_threshold=sim_dup, max_chars=budget_chars)
    ids, blocks = [], []
    for i, d in enumerate(comp, 1):
        ids.append(_doc_id(d))
        txt = " ".join(_doc_text(d).strip().split())
        blocks.append(f"[{i}] {txt}")
    return "\n".join(blocks), ids, comp

# ---- Prompt bits (optionally reused) ----
SYSTEM_MSG = (
    "You are a cautious home-repair assistant. Use only the provided sources. "
    "If gas, electrical, or appliance work is risky, warn and ask if the user wishes to proceed. "
    "Cite sources with bracket numbers like [1], [2]. If unsure, say so."
)

def build_user_message(query: str, context: str) -> str:
    """
    Return a compact user message embedding the SOURCES and TASK.
    """
    return textwrap.dedent(f"""
    [SOURCES]
    {context}

    [TASK]
    Answer the user's question using only [SOURCES]. Cite with [#]. Be concise and actionable.

    [USER QUESTION]
    {query}
    """).strip()

# ---- TinyLlama chat (optional reuse in Week5-2) ----
_tok = None
_llm = None

def generate_with_tinyllama_chat(system_msg: str, user_msg: str,
                                 max_new_tokens: int = 256, temperature: float = 0.0):
    """
    Minimal chat-format generator for TinyLlama; returns a small namespace:
    .answer, .tokens_in, .tokens_out, .latency_s
    """
    assert LLM_MODEL_ID, "Call configure(..., llm_model_id=...) before generate_with_tinyllama_chat()."
    import torch, time
    from transformers import AutoTokenizer, AutoModelForCausalLM

    global _tok, _llm
    if _llm is None:
        use_cuda = torch.cuda.is_available()
        use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)
        _tok = AutoTokenizer.from_pretrained(LLM_MODEL_ID, use_fast=True)
        _llm = AutoModelForCausalLM.from_pretrained(LLM_MODEL_ID, dtype=dtype, device_map="auto").eval()

    # build chat prompt via apply_chat_template
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user",   "content": user_msg},
    ]
    ids = _tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(_llm.device)
    tokens_in = int(ids.shape[-1])
    do_sample = temperature is not None and temperature > 0.15
    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample)
    if do_sample: gen_kwargs["temperature"] = float(temperature)

    t0 = time.time()
    out = _llm.generate(ids, **gen_kwargs)
    t1 = time.time()
    new_ids = out[0, tokens_in:]
    tokens_out = int(new_ids.shape[-1])
    ans = _tok.decode(new_ids, skip_special_tokens=True).strip()

    # simple namespace-like object
    class _R: pass
    r = _R(); r.answer = ans; r.tokens_in = tokens_in; r.tokens_out = tokens_out; r.latency_s = round(t1-t0,3)
    return r
