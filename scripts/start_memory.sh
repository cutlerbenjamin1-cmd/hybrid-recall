#!/usr/bin/env bash
# Start the hybrid-recall memory service (TCP daemon, default 127.0.0.1:8767).
# Override the embedding endpoint with EMBED_SERVER_URL if it isn't on :8000.
# Override the port with MEMORY_PORT.
cd "$(dirname "$0")/.." || exit 1
exec python tools/memory_service.py "$@"
