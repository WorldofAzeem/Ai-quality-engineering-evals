#!/usr/bin/env bash
set -e

echo "=== 1. Installing Python & Node eval frameworks ==="
pip install --upgrade pip
pip install -r requirements.txt
npm install -g promptfoo

echo "=== 2. Pre-pulling lightweight Ollama models ==="
nohup ollama serve > /tmp/ollama-setup.log 2>&1 &
sleep 3
ollama pull llama3.2:1b
ollama pull nomic-embed-text

echo "=== 3. Configuring DeepEval for local Ollama ==="
deepeval set-ollama --model=llama3.2:1b || true

echo "=== Setup complete ==="