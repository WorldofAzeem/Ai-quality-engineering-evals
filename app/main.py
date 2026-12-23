import os
from fastapi import FastAPI
from opentelemetry import trace
from openinference.instrumentation.ollama import OllamaInstrumentor
from phoenix.otel import register

PHOENIX_PROJECT_NAME = os.getenv("PHOENIX_PROJECT_NAME", "ai-qa-eval-lab")
PHOENIX_ENDPOINT = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://127.0.0.1:6006")

# Register Phoenix OTel tracer before importing/calling ollama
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


def embed_text(text: str, model: str = "nomic-embed-text") -> list[float]:
    with tracer.start_as_current_span("rag.embed") as span:
        span.set_attribute("embedding.model", model)
        span.set_attribute("input.char_count", len(text))
        res = ollama.embeddings(model=model, prompt=text)
        return res["embedding"]


def generate_answer(prompt: str, model: str = "llama3.2:1b") -> str:
    with tracer.start_as_current_span("rag.generate") as span:
        span.set_attribute("llm.model_name", model)
        res = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return res["message"]["content"]


@app.post("/ingest")
def ingest():
    with tracer.start_as_current_span("rag.ingest") as span:
        # Keep your existing app/docs chunking + vector_index.json write logic here,
        # calling embed_text(...) per chunk.
        span.set_attribute("ingest.status", "ok")
        return {"status": "ingested"}


@app.post("/ask")
def ask(payload: dict):
    question = payload.get("question", "")
    with tracer.start_as_current_span("rag.ask") as span:
        span.set_attribute("input.value", question)
        _query_vec = embed_text(question)

        with tracer.start_as_current_span("rag.retrieve") as r_span:
            # Keep your existing top-k JSON vector_index.json retrieval here.
            retrieved_chunks: list[str] = []
            r_span.set_attribute("retrieval.top_k", len(retrieved_chunks))

        context = "\n\n".join(retrieved_chunks)
        prompt = f"Answer only from context:\n{context}\n\nQuestion: {question}"
        answer = generate_answer(prompt)
        span.set_attribute("output.value", answer)
        return {"answer": answer, "sources": []}