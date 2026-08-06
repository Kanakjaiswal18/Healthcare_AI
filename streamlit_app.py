"""
streamlit_app.py

Optional lightweight demo UI for the Healthcare AI Copilot, using the
`streamlit` dependency already listed in requirements.txt. This talks
to the same FAISS index built by DataFetch.py — either directly
in-process, or by calling APIBackend.py if it's already running.

Run with:
    streamlit run streamlit_app.py
"""

import os
import json
from pathlib import Path

import numpy as np
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
from transformers import pipeline

INDEX_DIR   = Path(os.getenv("INDEX_DIR", "./index_store"))
INDEX_PATH  = INDEX_DIR / "faiss_index.bin"
META_PATH   = INDEX_DIR / "chunks_metadata.json"
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEN_MODEL   = os.getenv("GEN_MODEL", "google/flan-t5-base")
TOP_K       = 4

st.set_page_config(page_title="Healthcare AI Copilot", page_icon="🩺", layout="centered")

@st.cache_resource(show_spinner="Loading local models (first run only)…")
def load_models():
    embedder = SentenceTransformer(EMBED_MODEL)
    generator = pipeline("text2text-generation", model=GEN_MODEL)
    return embedder, generator

@st.cache_resource(show_spinner="Loading vector index…")
def load_index():
    if not INDEX_PATH.exists() or not META_PATH.exists():
        return None, []
    index = faiss.read_index(str(INDEX_PATH))
    chunks = json.loads(META_PATH.read_text())
    return index, chunks

def retrieve(query, embedder, index, chunks, k=TOP_K):
    if index is None:
        return []
    qvec = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(qvec)
    scores, ids = index.search(qvec.astype(np.float32), k)
    return [
        {**chunks[i], "score": float(s)}
        for s, i in zip(scores[0], ids[0]) if i != -1 and i < len(chunks)
    ]

def answer(query, context_chunks, generator):
    if not context_chunks:
        return "I couldn't find anything relevant in the indexed documents."
    context = "\n\n".join(f"[{c['source']}] {c['text']}" for c in context_chunks)
    prompt = (
        "You are a careful healthcare information assistant. Answer using "
        "ONLY the context below. If it doesn't contain the answer, say so. "
        "Never give a medical diagnosis.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    )
    out = generator(prompt, max_new_tokens=256, do_sample=False)
    return out[0]["generated_text"].strip()

st.title("🩺 Healthcare AI Copilot")
st.caption("RAG assistant for querying healthcare documents — FAISS + Sentence-Transformers + a local, free LLM.")

index, chunks = load_index()
if index is None:
    st.warning("No index found yet. Add documents to `./healthcare_docs` and run `python DataFetch.py` first.")
else:
    st.info(f"Index ready — {index.ntotal} chunks from {len({c['source'] for c in chunks})} document(s).")

query = st.text_input("Ask a question about your indexed documents:")
if query:
    embedder, generator = load_models()
    with st.spinner("Retrieving relevant passages and generating an answer…"):
        results = retrieve(query, embedder, index, chunks)
        response = answer(query, results, generator)

    st.markdown("### Answer")
    st.write(response)

    if results:
        st.markdown("### Sources")
        for r in results:
            with st.expander(f"{r['source']}  ·  similarity {r['score']:.3f}"):
                st.write(r["text"])

st.caption("Informational only — not a substitute for professional medical advice.")
