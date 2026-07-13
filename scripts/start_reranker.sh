#!/usr/bin/env bash
# OPTIONAL: start a local BGE cross-encoder reranker for hybrid-recall.
# Serves POST /v1/rerank on http://127.0.0.1:8001 (matches RERANKER_URL default).
#
# hybrid-recall works WITHOUT this - reranking is off by default and every
# search falls back gracefully if the reranker is absent. Only start this if
# you want to pass rerank=true for extra precision.
#
# Requires llama-server with reranking support and a bge-reranker-v2-m3 GGUF
# in ./models (see models/README.md).
set -e
cd "$(dirname "$0")/.."
: "${LLAMA_SERVER_BIN:=llama-server}"
: "${RERANK_MODEL:=models/bge-reranker-v2-m3-Q8_0.gguf}"
: "${RERANK_PORT:=8001}"

exec "$LLAMA_SERVER_BIN" -m "$RERANK_MODEL" --host 127.0.0.1 --port "$RERANK_PORT" \
  --reranking -ngl 99 -c 8192 --parallel 1
