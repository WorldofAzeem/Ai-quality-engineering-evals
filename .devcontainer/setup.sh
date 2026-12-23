#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="/home/codespace/.python/current/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

# Ensure user/site-packages CLI directories are on PATH
SITE_BIN="$("$PYTHON_BIN" -c "import site; print(site.getusersitepackages() + '/bin')" 2>/dev/null || true)"
export PATH="$HOME/.local/bin:${SITE_BIN}:$PATH"

echo "=== 1. Installing Python & Node eval frameworks ==="
"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install -r requirements.txt
npm install -g promptfoo

echo "=== 2. Installing Ollama (if missing) ==="
if ! command -v ollama >/dev/null 2>&1; then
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

echo "=== Setup complete ==="