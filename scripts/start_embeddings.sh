#!/usr/bin/env bash
# Start a local Qwen3-Embedding-4B server for hybrid-recall.
# OpenAI-compatible embeddings on http://127.0.0.1:8000 (matches EMBED_SERVER_URL default).
#
# Requires llama-server (from llama.cpp) on PATH, or set LLAMA_SERVER_BIN.
# Download the model into ./models first - see models/README.md.
# Run this in its own terminal and wait for "server is listening" before querying.
set -e
cd "$(dirname "$0")/.."
: "${LLAMA_SERVER_BIN:=llama-server}"
: "${EMBED_MODEL:=models/Qwen3-Embedding-4B-Q8_0.gguf}"
: "${EMBED_PORT:=8000}"

# --pooling mean is required for this model. -ub must be >= the client's max
# single-input tokens (EMBED_MAX_TOKENS, default 4500) or the server returns
# HTTP 500 "input too large". Add -fa for flash attention on capable GPUs.
exec "$LLAMA_SERVER_BIN" -m "$EMBED_MODEL" --host 127.0.0.1 --port "$EMBED_PORT" \
  --embedding --pooling mean -ngl 99 -c 16384 -b 8192 -ub 5120 --parallel 1 --cont-batching
