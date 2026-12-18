"""
Shared configuration for RAG retrieval tools.

Anti-magnet configuration prevents generic LLM/prompt docs from dominating
unrelated queries in semantic search. These docs have high-frequency terms
that match almost any query.
"""

import os
import re


def _env_number(name: str, default, kind=float, minimum=None):
    """A number from the environment, or default when the variable is unset or empty. A value that does not parse,
    or is below minimum, is an error that names the variable."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = kind(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a valid {kind.__name__}") from None
    if minimum is not None and value < minimum:
        raise ValueError(f"{name}={raw!r} is below its minimum of {minimum}")
    return value

# =============================================================================
# Service endpoints (single source of truth; override via environment variables)
#
# Both are OpenAI-compatible HTTP services:
#   EMBED_SERVER_URL - embedding server (llama-server w/ Qwen3-Embedding-4B, 2560-d)
#   RERANKER_URL     - reranker (BGE cross-encoder). Only hit when a caller opts
#                      into reranking (or RERANK_BY_DEFAULT is set); a reranker
#                      is NOT required to run.
# Defaults are localhost so the whole stack runs on one machine out of the box.
# =============================================================================
EMBED_SERVER_URL = os.environ.get("EMBED_SERVER_URL", "http://127.0.0.1:8000/v1/embeddings")
RERANKER_URL = os.environ.get("RERANKER_URL", "http://127.0.0.1:8001/v1/rerank")
# Default of the rerank option of docs_hybrid, retrieve and memory search; off so the stack runs on one model.
RERANK_BY_DEFAULT = os.environ.get("RERANK_BY_DEFAULT", "").strip().lower() in ("1", "true", "yes")

# docs_hybrid: when the results were reranked and the best rerank_score is below this, a note says the corpus may hold
# nothing on the question. Set for BGE-reranker-v2-m3: on 54 labelled queries over a 4M-chunk corpus, 0.5 flagged 13
# of the 21 the corpus could not answer and none of the 33 it answered (lowest 1.04); off-topic look-alikes can score
# up to about 3, so the note is a hint. Another reranker scores on another scale: recalibrate, or set -1000 to turn the
# note off.
DOCS_LOW_RERANK = _env_number("DOCS_LOW_RERANK", 0.5)
# docs_search exact: how many chunks that match by word stem are read (in index order) for the literal check.
DOCS_EXACT_SCAN = _env_number("DOCS_EXACT_SCAN", 10_000, int, minimum=1)
# docs_search terms: most terms one call may hold.
DOCS_BATCH_MAX = _env_number("DOCS_BATCH_MAX", 50, int, minimum=1)

# RRF fusion constant for hybrid search
RRF_K = 60

# Anti-magnet configuration - prevents generic LLM/prompt docs from dominating unrelated queries
MAGNET_PATH_PATTERNS = [
    "prompt-engineering",
    "prompts/",
    "llm/",
    "cheatsheets/",
    "tool-calling",
    "json-schema",
    "agent-architectures",
]

# Only allow magnet paths if query contains these explicit triggers
MAGNET_ALLOW_TRIGGERS = {
    "prompt", "prompting", "system prompt", "tool calling", "tool use",
    "json schema", "function calling", "claude", "qwen", "gpt", "llm",
    "mcp", "anthropic", "openai", "agent", "rag", "embedding",
    "transformer", "inference", "context window", "token",
}

# RRF penalty multiplier for magnet sources when triggers absent
MAGNET_PENALTY = 0.1  # 90% score reduction

# Floor for vector hits. Scale of last-token vectors with the query instruction: a relevant hit scores
# roughly 0.5 to 0.75, unrelated text about 0.2.
SEMANTIC_THRESHOLD = 0.25

# Lexical gate: if FTS5 returns fewer than this, boost semantic threshold
LEXICAL_GATE_MIN_RESULTS = 2
LEXICAL_GATE_BOOSTED_THRESHOLD = 0.4  # Higher bar when no lexical anchor


def query_has_magnet_triggers(query: str) -> bool:
    """Check if query contains LLM/prompt-related terms that justify magnet docs.

    Word-boundary match: plain substring matching let 'storage', 'paragraph',
    'average' and 'dragon' all trip the 'rag' trigger and allow magnet docs
    on unrelated queries.
    """
    query_lower = query.lower()
    return any(
        re.search(rf"\b{re.escape(trigger)}\b", query_lower)
        for trigger in MAGNET_ALLOW_TRIGGERS
    )


def is_magnet_path(path: str) -> bool:
    """Check if path matches known magnet patterns."""
    if not path:
        return False
    path_lower = path.lower()
    return any(pattern in path_lower for pattern in MAGNET_PATH_PATTERNS)
