from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from opentelemetry import trace
from openinference.instrumentation.ollama import OllamaInstrumentor
from phoenix.otel import register
from pydantic import BaseModel, Field

PHOENIX_PROJECT_NAME = os.getenv("PHOENIX_PROJECT_NAME", "ai-qa-eval-lab")
PHOENIX_ENDPOINT = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://127.0.0.1:6006")
MODEL_NAME = os.getenv("MODEL_NAME", "llama3.2:1b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Register Phoenix OTel tracer before importing or calling ollama
tracer_provider = register(
    project_name=PHOENIX_PROJECT_NAME,
    endpoint=f"{PHOENIX_ENDPOINT}/v1/traces",
    protocol="http/protobuf",
    batch=True,
)
OllamaInstrumentor().instrument(tracer_provider=tracer_provider)

import ollama  # noqa: E402

tracer = trace.get_tracer(__name__)
app = FastAPI(title="Local RAG QA Lab")

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
INDEX_PATH = BASE_DIR / "vector_index.json"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Policy question to answer")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of chunks to retrieve")


class SourceChunk(BaseModel):
    source: str
    chunk_index: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


def _chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        chunk = cleaned[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def embed_text(text: str, model: str = EMBED_MODEL) -> list[float]:
    with tracer.start_as_current_span("rag.embed") as span:
        span.set_attribute("embedding.model", model)
        span.set_attribute("input.char_count", len(text))
        res = ollama.embeddings(model=model, prompt=text)
        embedding = res.get("embedding")
        if not isinstance(embedding, list):
            raise RuntimeError("Ollama embeddings response missing 'embedding' list.")
        return [float(x) for x in embedding]


def generate_answer(prompt: str, model: str = MODEL_NAME) -> str:
    with tracer.start_as_current_span("rag.generate") as span:
        span.set_attribute("llm.model_name", model)
        res = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        message = res.get("message", {})
        return str(message.get("content", "")).strip()


def _load_index() -> list[dict[str, Any]]:
    if not INDEX_PATH.exists():
        return []
    with INDEX_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


@app.get("/health")
def health() -> dict[str, Any]:
    index = _load_index()
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "embed_model": EMBED_MODEL,
        "indexed_chunks": len(index),
        "phoenix_project": PHOENIX_PROJECT_NAME,
    }


@app.post("/ingest")
def ingest() -> dict[str, Any]:
    with tracer.start_as_current_span("rag.ingest") as span:
        if not DOCS_DIR.exists():
            raise HTTPException(status_code=404, detail=f"Docs directory not found: {DOCS_DIR}")

        md_files = sorted(DOCS_DIR.glob("*.md"))
        records: list[dict[str, Any]] = []

        for path in md_files:
            content = path.read_text(encoding="utf-8")
            chunks = _chunk_text(content)
            for idx, chunk in enumerate(chunks):
                vector = embed_text(chunk, model=EMBED_MODEL)
                records.append(
                    {
                        "source": path.name,
                        "chunk_index": idx,
                        "text": chunk,
                        "embedding": vector,
                    }
                )

        INDEX_PATH.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        span.set_attribute("ingest.files_count", len(md_files))
        span.set_attribute("ingest.chunks_count", len(records))
        span.set_attribute("ingest.status", "ok")
        return {
            "status": "ingested",
            "files": [p.name for p in md_files],
            "chunks": len(records),
            "index_path": str(INDEX_PATH),
        }


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    index = _load_index()
    if not index:
        raise HTTPException(
            status_code=400,
            detail="Vector index is empty. Call POST /ingest first.",
        )

    with tracer.start_as_current_span("rag.ask") as span:
        span.set_attribute("input.value", question)
        span.set_attribute("retrieval.top_k", payload.top_k)

        query_vec = embed_text(question, model=EMBED_MODEL)

        with tracer.start_as_current_span("rag.retrieve") as r_span:
            scored: list[tuple[float, dict[str, Any]]] = []
            for row in index:
                score = _cosine_similarity(query_vec, row.get("embedding", []))
                scored.append((score, row))
            scored.sort(key=lambda item: item[0], reverse=True)
            top_hits = scored[: payload.top_k]

            sources = [
                SourceChunk(
                    source=str(row.get("source", "unknown")),
                    chunk_index=int(row.get("chunk_index", 0)),
                    score=round(float(score), 4),
                    text=str(row.get("text", "")),
                )
                for score, row in top_hits
            ]
            r_span.set_attribute("retrieval.returned_count", len(sources))

        context_blocks = [
            f"[{s.source}#chunk-{s.chunk_index}] {s.text}" for s in sources
        ]
        context = "\n\n".join(context_blocks)
        prompt = (
            "Answer strictly from the provided policy context. "
            "Include inline source tags like [warranty_policy.md#chunk-0]. "
            "If the context does not contain the answer, say you do not know.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}"
        )

        answer = generate_answer(prompt, model=MODEL_NAME)
        span.set_attribute("output.value", answer)
        return AskResponse(answer=answer, sources=sources)