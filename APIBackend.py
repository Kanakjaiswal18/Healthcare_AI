"""
APIBackend.py

FastAPI backend for the Healthcare AI Copilot — a Retrieval-Augmented
Generation (RAG) assistant for querying healthcare documents and
generating context-aware responses.

Run with:
    uvicorn APIBackend:app --host 0.0.0.0 --port 8000

Fully free / local stack:
  - Sentence-Transformers          -> query & document embeddings
  - FAISS                          -> vector search / retrieval
  - Hugging Face Transformers      -> local LLM for generation (FLAN-T5,
                                       downloaded once, runs on CPU, no
                                       API key, no per-token cost)
  - FastAPI                        -> API service layer

Changes vs. the original Mighty Networks version:
- Removed Mighty Networks, PostgreSQL/pgvector, and Azure OpenAI entirely.
- Retrieval now hits a local FAISS index built by DataFetch.py instead
  of a Postgres+pgvector table.
- Generation uses a local, free Hugging Face model instead of a paid
  Azure OpenAI chat deployment — no API keys required anywhere.
- Endpoints are scoped to the RAG use case: /chat (ask a question over
  the indexed documents), /upload (add a new document), /reindex
  (rebuild the vector index), /health (service + index status).
"""

import os
import json
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List, Optional

import numpy as np
import faiss
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from transformers import pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────────────────
INDEX_DIR   = Path(os.getenv("INDEX_DIR", "./index_store"))
DOCS_DIR    = Path(os.getenv("DOCS_DIR", "./healthcare_docs"))
INDEX_PATH  = INDEX_DIR / "faiss_index.bin"
META_PATH   = INDEX_DIR / "chunks_metadata.json"

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEN_MODEL   = os.getenv("GEN_MODEL", "google/flan-t5-base")   # free, local, no API key
TOP_K       = int(os.getenv("TOP_K", 4))
MIN_SCORE   = float(os.getenv("MIN_SCORE", 0.25))             # cosine-similarity floor

_state = {"embed_model": None, "gen_pipe": None, "index": None, "chunks": []}


# ── Pydantic models ──────────────────────────────────────────────────────────
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    query: str
    session_id: str
    history: List[ChatMessage] = []
    top_k: Optional[int] = None

class Source(BaseModel):
    source: str
    chunk_id: str
    snippet: str
    score: float

class ChatResponse(BaseModel):
    response: str
    sources: List[Source]
    intent: str = "rag_answer"


# ── Index loading ────────────────────────────────────────────────────────────
def load_index_and_chunks():
    if not INDEX_PATH.exists() or not META_PATH.exists():
        log.warning("No index found yet. Run `python DataFetch.py` first to build it.")
        return None, []
    index = faiss.read_index(str(INDEX_PATH))
    chunks = json.loads(META_PATH.read_text())
    log.info(f"Loaded FAISS index — {index.ntotal} vectors, {len(chunks)} chunk records.")
    return index, chunks


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting Healthcare AI Copilot backend…")

    log.info(f"Loading embedding model: {EMBED_MODEL} (local, free)")
    _state["embed_model"] = SentenceTransformer(EMBED_MODEL)

    log.info(f"Loading generation model: {GEN_MODEL} (local, free, no API key)")
    _state["gen_pipe"] = pipeline("text2text-generation", model=GEN_MODEL)

    index, chunks = load_index_and_chunks()
    _state["index"] = index
    _state["chunks"] = chunks

    log.info("Healthcare AI Copilot backend ready.")
    yield
    log.info("Shutting down.")


app = FastAPI(title="Healthcare AI Copilot", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Retrieval ────────────────────────────────────────────────────────────────
def retrieve(query: str, k: int) -> List[dict]:
    index, chunks = _state["index"], _state["chunks"]
    if index is None or not chunks:
        return []
    qvec = _state["embed_model"].encode([query], convert_to_numpy=True)
    faiss.normalize_L2(qvec)
    scores, ids = index.search(qvec.astype(np.float32), k)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1 or idx >= len(chunks):
            continue
        c = chunks[idx]
        results.append({**c, "score": float(score)})
    return results


# ── Generation ───────────────────────────────────────────────────────────────
def build_prompt(query: str, context_chunks: List[dict]) -> str:
    context = "\n\n".join(f"[{c['source']}] {c['text']}" for c in context_chunks)
    return (
        "You are a careful healthcare information assistant. "
        "Answer the question using ONLY the context below. "
        "If the context does not contain the answer, say you don't have "
        "enough information in the indexed documents. Never give a medical "
        "diagnosis or prescribe treatment — only summarize what the "
        "documents say.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )

def generate_answer(query: str, context_chunks: List[dict]) -> str:
    if not context_chunks:
        return (
            "I couldn't find anything relevant to that in the indexed documents. "
            "Try rephrasing your question, or add more documents to the "
            "healthcare_docs folder and re-run DataFetch.py."
        )
    prompt = build_prompt(query, context_chunks)
    gen = _state["gen_pipe"](prompt, max_new_tokens=256, do_sample=False)
    return gen[0]["generated_text"].strip()


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    index = _state["index"]
    return {
        "status": "ok",
        "backend": "faiss + sentence-transformers + flan-t5 (fully local, free)",
        "vectors": index.ntotal if index is not None else 0,
        "documents_indexed": len({c["source"] for c in _state["chunks"]}),
        "embed_model": EMBED_MODEL,
        "gen_model": GEN_MODEL,
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    k = req.top_k or TOP_K
    retrieved = retrieve(query, k)
    strong = [r for r in retrieved if r["score"] >= MIN_SCORE]

    answer = generate_answer(query, strong or retrieved[:1])

    sources = [
        Source(
            source=r["source"],
            chunk_id=r["chunk_id"],
            snippet=(r["text"][:220] + "…") if len(r["text"]) > 220 else r["text"],
            score=round(r["score"], 4),
        )
        for r in retrieved
    ]

    return ChatResponse(response=answer, sources=sources)

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Add a new document to the ingestion pipeline's source folder.
    Call /reindex (or run `python DataFetch.py`) afterward to embed it."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    dest = DOCS_DIR / file.filename
    contents = await file.read()
    dest.write_bytes(contents)
    return {
        "status": "ok",
        "saved_to": str(dest),
        "note": "Call POST /reindex (or run DataFetch.py) to index this file.",
    }

@app.post("/reindex")
async def reindex():
    """Re-run the document pipeline in-process and hot-reload the index."""
    import DataFetch
    DataFetch.build_index()
    index, chunks = load_index_and_chunks()
    _state["index"] = index
    _state["chunks"] = chunks
    return {"status": "ok", "vectors": index.ntotal if index else 0}
