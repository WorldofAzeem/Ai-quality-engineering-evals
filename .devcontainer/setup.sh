#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="$(command -v python3 || command -v python)"
if [ -z "$PYTHON_BIN" ] || [ ! -x "$PYTHON_BIN" ]; then
  echo "Error: Python 3 executable not found on PATH." >&2
  exit 1
fi

SITE_BIN="$("$PYTHON_BIN" -c "import site; print(site.getusersitepackages() + '/bin')" 2>/dev/null || true)"
export PATH="$HOME/.local/bin:${SITE_BIN}:$PATH"

echo "=== 1. Installing Python & Node eval frameworks ==="
"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install -r requirements.txt
npm install -g promptfoo

echo "=== 1b. Ensuring Git & Git LFS are installed ==="
if ! command -v git >/dev/null 2>&1 || ! command -v git-lfs >/dev/null 2>&1; then
  if [ "$(id -u)" -eq 0 ]; then
    apt-get update && apt-get install -y --no-install-recommends git git-lfs
  else
    sudo apt-get update && sudo apt-get install -y --no-install-recommends git git-lfs
  fi
fi
git lfs install --skip-repo || git lfs install

echo "=== 2. Installing Ollama (if missing) ==="
if ! command -v ollama >/dev/null 2>&1; then
  if ! command -v zstd >/dev/null 2>&1; then
    if [ "$(id -u)" -eq 0 ]; then
      apt-get update && apt-get install -y --no-install-recommends zstd
    else
      sudo apt-get update && sudo apt-get install -y --no-install-recommends zstd
    fi
  fi
  curl -fsSL https://ollama.com/install.sh | sh
fi

echo "=== 3. Starting Ollama and pre-pulling lightweight models ==="
if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  nohup ollama serve >/tmp/ollama-setup.log 2>&1 &
  for i in $(seq 1 20); do
    curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break
    sleep 1
  done
fi

ollama pull llama3.2:1b
ollama pull nomic-embed-text

echo "=== 4. Configuring DeepEval for local Ollama ==="
if command -v deepeval >/dev/null 2>&1; then
  deepeval set-ollama --model=llama3.2:1b || true
elif [ -n "$SITE_BIN" ] && [ -x "$SITE_BIN/deepeval" ]; then
  "$SITE_BIN/deepeval" set-ollama --model=llama3.2:1b || true
else
  echo "Warning: deepeval CLI not found on PATH; skipping set-ollama."
fi

# Persist CLI PATH for future interactive shells
if [ -n "$SITE_BIN" ]; then
  grep -q "$SITE_BIN" "$HOME/.bashrc" 2>/dev/null || echo "export PATH=\"$SITE_BIN:\$PATH\"" >> "$HOME/.bashrc"
fi
grep -q '.local/bin' "$HOME/.bashrc" 2>/dev/null || echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.bashrc"

echo "Deepeval folder setup for reporting..."
mkdir -p reports/deepeval

if ! grep -q "DEEPEVAL_RESULTS_FOLDER" "$HOME/.bashrc" 2>/dev/null; then
  cat << 'EOF' >> "$HOME/.bashrc"
export DEEPEVAL_RESULTS_FOLDER="/workspaces/Ai-quality-engineering-evals/reports/deepeval"
export DEEPEVAL_LOCAL_STORE="sqlite"
export DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE="300"
EOF
fi
echo "=== Setup complete ==="