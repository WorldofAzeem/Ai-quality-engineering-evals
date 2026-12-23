#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="/home/codespace/.python/current/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

# Ensure user/site-packages CLI directories are on PATH
SITE_BIN="$("$PYTHON_BIN" -c "import site; print(site.getusersitepackages() + '/bin')" 2>/dev/null || true)"
export PATH="$HOME/.local/bin:${SITE_BIN}:$PATH"

wait_for_url() {
  local name="$1"
  local url="$2"
  local max_tries="${3:-20}"
  for i in $(seq 1 "$max_tries"); do
    if curl -sf --max-time 3 "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "Warning: $name did not respond at $url within ${max_tries}s."
  return 1
}

# 1. Start Ollama if not already running
if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  nohup ollama serve >/tmp/ollama.log 2>&1 &
  wait_for_url "Ollama" "http://127.0.0.1:11434/api/tags" 20 || true
fi

# 2. Start Arize Phoenix tracing UI if not already running
if ! curl -sf http://127.0.0.1:6006 >/dev/null 2>&1; then
  nohup "$PYTHON_BIN" -m phoenix.server.main serve >/tmp/phoenix.log 2>&1 &
  wait_for_url "Phoenix" "http://127.0.0.1:6006" 30 || true
fi

# 3. Start FastAPI RAG app if not already running
if ! curl -sf http://127.0.0.1:8000/openapi.json >/dev/null 2>&1; then
  nohup "$PYTHON_BIN" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 >/tmp/uvicorn.log 2>&1 &
  wait_for_url "FastAPI" "http://127.0.0.1:8000/openapi.json" 25 || true
fi

# 4. Auto-ingest policy docs only if vector_index.json does not exist yet
if [ -d "app/docs" ] && [ ! -f "app/vector_index.json" ]; then
  curl -sf -X POST http://127.0.0.1:8000/ingest >/tmp/ingest.log 2>&1 || true
fi

# 5. Print actual health status
echo "=== Service Status ==="
for name_url in \
  "Ollama|http://127.0.0.1:11434/api/tags" \
  "Phoenix|http://127.0.0.1:6006" \
  "FastAPI|http://127.0.0.1:8000/openapi.json"; do
  name="${name_url%%|*}"
  url="${name_url##*|}"
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 "$url" || true)
  printf "%-10s HTTP %s  (%s)\n" "$name" "$code" "$url"
done