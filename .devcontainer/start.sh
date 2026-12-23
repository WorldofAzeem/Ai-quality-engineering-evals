#!/usr/bin/env bash
set -e

# 1. Start Ollama if not already running
if ! curl -sf http://127.0.0.1:11434 > /dev/null 2>&1; then
  nohup ollama serve > /tmp/ollama.log 2>&1 &
  sleep 3
fi

# 2. Start Arize Phoenix tracing UI if not already running
if ! curl -sf http://127.0.0.1:6006 > /dev/null 2>&1; then
  nohup phoenix serve > /tmp/phoenix.log 2>&1 &
  sleep 4
fi

# 3. Start FastAPI RAG app if not already running
if ! curl -sf http://127.0.0.1:8000/docs > /dev/null 2>&1; then
  nohup uvicorn app.main:app --host 0.0.0.0 --port 8000 > /tmp/uvicorn.log 2>&1 &
  sleep 3
fi

# 4. Auto-ingest policy docs if app/docs exists
if [ -d "app/docs" ]; then
  curl -sf -X POST http://127.0.0.1:8000/ingest > /tmp/ingest.log 2>&1 || true
fi

echo "Ready: Ollama (:11434), Phoenix (:6006), and RAG API (:8000/docs)."