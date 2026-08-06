"""
DataFetch.py

Document ingestion & indexing pipeline for the Healthcare AI Copilot.

Reads healthcare documents (PDF, TXT, MD, CSV) from a local folder,
splits them into overlapping chunks, embeds each chunk with a free,
local Sentence-Transformers model, and builds a FAISS vector index
for fast semantic retrieval.

100% free / local — no API keys, no cloud services required.

Usage:
    python DataFetch.py

Environment variables (optional, all have sensible defaults):
    DOCS_DIR        Folder containing source documents    (default: ./healthcare_docs)
    INDEX_DIR       Folder where the index is written      (default: ./index_store)
    EMBED_MODEL     Sentence-Transformers model name        (default: sentence-transformers/all-MiniLM-L6-v2)
    CHUNK_SIZE      Words per chunk                         (default: 300)
    CHUNK_OVERLAP   Word overlap between consecutive chunks (default: 50)

Changes vs. the original Mighty Networks version:
- Removed all Mighty Networks / PostgreSQL / Azure OpenAI dependencies.
- Source data is now local healthcare documents (PDF/TXT/MD/CSV) instead
  of a social-network API.
- Embeddings are computed locally with Sentence-Transformers instead of
  a paid Azure OpenAI embedding deployment.
- The vector store is a local FAISS index instead of pgvector/Postgres.
- Smart-diff logic is preserved conceptually: unchanged files (by
  mtime+size hash) are not re-embedded on subsequent runs.
"""

import os
import re
import json
import hashlib
import logging
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────────────────
DOCS_DIR      = Path(os.getenv("DOCS_DIR", "./healthcare_docs"))
INDEX_DIR     = Path(os.getenv("INDEX_DIR", "./index_store"))
EMBED_MODEL   = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", 300))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
SUPPORTED_EXT = {".pdf", ".txt", ".md", ".csv"}

INDEX_PATH    = INDEX_DIR / "faiss_index.bin"
META_PATH     = INDEX_DIR / "chunks_metadata.json"
MANIFEST_PATH = INDEX_DIR / "manifest.json"


# ── File readers ───────────────────────────────────────────────────────────
def read_pdf(path: Path) -> str:
    try:
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception as e:
        log.warning(f"Could not read PDF {path}: {e}")
        return ""

def read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        log.warning(f"Could not read {path}: {e}")
        return ""

def read_csv(path: Path) -> str:
    try:
        import pandas as pd
        df = pd.read_csv(path)
        return df.to_string(index=False)
    except Exception as e:
        log.warning(f"Could not read CSV {path}: {e}")
        return ""

def load_raw_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return read_pdf(path)
    if ext == ".csv":
        return read_csv(path)
    return read_text_file(path)

def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# ── Chunking ───────────────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        chunk_words = words[start:start + chunk_size]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break
    return chunks


# ── File hashing (for smart incremental re-indexing) ─────────────────────────
def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    h.update(str(path.stat().st_mtime_ns).encode())
    h.update(str(path.stat().st_size).encode())
    return h.hexdigest()

def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text())
        except Exception:
            return {}
    return {}

def save_manifest(manifest: dict):
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))


# ── Discover source documents ─────────────────────────────────────────────────
def discover_documents():
    if not DOCS_DIR.exists():
        log.warning(f"Docs directory {DOCS_DIR} does not exist — creating it.")
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        return []
    return [p for p in DOCS_DIR.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXT]


# ── Build / update the FAISS index ────────────────────────────────────────────
def build_index():
    print("=" * 56)
    print("  Healthcare AI Copilot — Document Ingestion Pipeline")
    print("=" * 56)

    files = discover_documents()
    if not files:
        print(f"⚠️  No documents found in {DOCS_DIR}. Add .pdf/.txt/.md/.csv files and re-run.")
        return

    print(f"\n📄 Found {len(files)} document(s) in {DOCS_DIR}")

    manifest = load_manifest()
    existing_meta = []
    if META_PATH.exists():
        try:
            existing_meta = json.loads(META_PATH.read_text())
        except Exception:
            existing_meta = []

    new_manifest = {}
    all_chunks = []   # list of {doc_id, source, chunk_id, text}
    changed_files = 0

    for path in files:
        rel = str(path.relative_to(DOCS_DIR))
        h = file_hash(path)
        new_manifest[rel] = h

        if manifest.get(rel) == h:
            # Unchanged since last run — reuse existing chunks, skip re-embedding.
            reused = [c for c in existing_meta if c["source"] == rel]
            all_chunks.extend(reused)
            continue

        changed_files += 1
        raw = clean_text(load_raw_text(path))
        if not raw:
            log.warning(f"No extractable text in {rel}, skipping.")
            continue

        pieces = chunk_text(raw)
        for i, piece in enumerate(pieces):
            all_chunks.append({
                "doc_id": rel,
                "source": rel,
                "chunk_id": f"{rel}::{i}",
                "text": piece,
            })

    print(f"  {changed_files} file(s) new or changed — re-embedding those.")
    print(f"  {len(all_chunks)} total chunks across all documents.")

    # Remove chunks belonging to files that no longer exist
    live_sources = {str(p.relative_to(DOCS_DIR)) for p in files}
    all_chunks = [c for c in all_chunks if c["source"] in live_sources]

    if not all_chunks:
        print("❌ No text extracted from any document. Nothing to index.")
        return

    print(f"\n⏳ Loading embedding model: {EMBED_MODEL} "
          f"(first run downloads it once, then it's cached locally, no API key needed)…")
    model = SentenceTransformer(EMBED_MODEL)

    print("⏳ Embedding chunks…")
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    # Normalize so inner-product search behaves like cosine similarity
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    META_PATH.write_text(json.dumps(all_chunks, indent=2))
    save_manifest(new_manifest)

    print(f"\n{'='*56}")
    print(f"✅ Done! Indexed {len(all_chunks)} chunks from {len(files)} documents.")
    print(f"📦 Index written to: {INDEX_PATH}")
    print(f"🕒 {datetime.now(timezone.utc).isoformat()}")


if __name__ == "__main__":
    build_index()
