import json
import math
import os
import time
from pathlib import Path

import ollama
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_NAME = os.getenv("MODEL_NAME", "llama3.2")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
DOCS_DIR = Path("app/docs")
INDEX_PATH = Path("app/vector_index.json")

app = FastAPI(title="Local RAG App Under Test (Zero-Compiler Store)")


class AskRequest(BaseModel):
    query: str
    top_k: int = 3


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    step = max(1, size - overlap)
    while start < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def load_index() -> list[dict]:
    if not INDEX_PATH.exists():
        return []
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


@app.post("/ingest")
def ingest_docs():
    """Loads .txt/.md files from app/docs and persists embeddings to JSON."""
    if not DOCS_DIR.is_dir():
        return {"ingested_chunks": 0, "warning": f"Create {DOCS_DIR} and add .txt/.md files"}

    records = []
    for path in sorted(DOCS_DIR.iterdir()):
        if path.suffix.lower() not in (".txt", ".md"):
            continue
        raw = path.read_text(encoding="utf-8")
        for idx, chunk in enumerate(chunk_text(raw)):
            chunk_id = f"{path.stem}_chunk_{idx + 1}"
            emb = ollama.embeddings(model=EMBED_MODEL, prompt=chunk)["embedding"]
            records.append(
                {
                    "id": chunk_id,
                    "source": path.name,
                    "text": chunk,
                    "embedding": emb,
                }
            )

    INDEX_PATH.write_text(json.dumps(records), encoding="utf-8")
    return {"ingested_chunks": len(records), "index_file": str(INDEX_PATH)}


@app.post("/ask")
def ask(req: AskRequest):
    start = time.perf_counter()
    records = load_index()
    if not records:
        return {
            "answer": "No documents ingested yet. Call POST /ingest first.",
            "citations": [],
            "retrieved_chunks": [],
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        }

    q_emb = ollama.embeddings(model=EMBED_MODEL, prompt=req.query)["embedding"]
    scored = sorted(
        records,
        key=lambda item: cosine_similarity(q_emb, item["embedding"]),
        reverse=True,
    )[: req.top_k]

    citations = [item["id"] for item in scored]
    chunks = [item["text"] for item in scored]
    context = "\n\n".join(f"[{cid}]\n{txt}" for cid, txt in zip(citations, chunks))

    prompt = (
        "Answer the question strictly using the provided context. "
        "Cite chunk IDs in brackets. If the answer is not in the context, say 'I don't know.'\n\n"
        f"Context:\n{context}\n\nQuestion: {req.query}"
    )

    resp = ollama.generate(model=MODEL_NAME, prompt=prompt)
    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    return {
        "answer": resp["response"],
        "citations": citations,
        "retrieved_chunks": chunks,
        "latency_ms": latency_ms,
    }