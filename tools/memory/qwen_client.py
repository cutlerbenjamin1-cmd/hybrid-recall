"""
Qwen3-Embedding-4B client for the memory service.

Drop-in replacement for tools.memory.embeddings public API:
    EMBED_DIM, EMBED_VERSION,
    embed_text, embed_text_np,
    embed_text_batch, embed_text_batch_np

Plus new primitives:
    embed_text_async, embed_batch_async, rerank, rerank_async, ping,
    embed_query, embed_query_async (search side: QUERY_INSTRUCTION + text)

Runtime (the memory_service path) talks to whatever embedding server
EMBED_SERVER_URL points at, local or remote. Bulk re-embed scripts can
point it at a faster GPU host for higher batch throughput.

Server returns L2-normalized vectors - do NOT renormalize client-side.
Reranker returns logits: sort desc by relevance_score.
"""

import asyncio
import logging
import os
import time
from typing import List, Tuple

import httpx
import numpy as np

# Endpoints come from the shared settings module (localhost defaults, env-overridable)
from tools.config import EMBED_SERVER_URL, RERANKER_URL

logger = logging.getLogger(__name__)

EMBED_DIM = 2560
EMBED_VERSION = "qwen3-4b-2560-last"
EMBED_MODEL_NAME = "qwen"
# The server pools on the last token: queries carry this instruction, stored texts are embedded without it.
QUERY_INSTRUCTION = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"

EMBED_TIMEOUT = float(os.environ.get("EMBED_SERVER_TIMEOUT", "10.0"))
RERANK_TIMEOUT = float(os.environ.get("RERANKER_TIMEOUT", "30.0"))
EMBED_RETRIES = int(os.environ.get("EMBED_SERVER_RETRIES", "2"))

# Clamp rerank inputs so query+doc stay inside the cross-encoder context.
# Verified 2026-06-10: the server handles 1000+ char docs fine; the old
# "500s above ~500 chars" failure no longer reproduces, so the previous
# 400-char clamp was needlessly truncating docs before scoring.
RERANK_MAX_DOC_CHARS = int(os.environ.get("RERANKER_MAX_DOC_CHARS", "1000"))
RERANK_MAX_QUERY_CHARS = int(os.environ.get("RERANKER_MAX_QUERY_CHARS", "300"))

_SYNC_CLIENT: httpx.Client | None = None
_ASYNC_CLIENT: httpx.AsyncClient | None = None


def _get_sync_client() -> httpx.Client:
    global _SYNC_CLIENT
    if _SYNC_CLIENT is None:
        _SYNC_CLIENT = httpx.Client(
            timeout=EMBED_TIMEOUT,
            limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
        )
    return _SYNC_CLIENT


def _get_async_client() -> httpx.AsyncClient:
    global _ASYNC_CLIENT
    if _ASYNC_CLIENT is None:
        _ASYNC_CLIENT = httpx.AsyncClient(
            timeout=EMBED_TIMEOUT,
            limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
        )
    return _ASYNC_CLIENT


class EmbedServerError(RuntimeError):
    pass


def _post_embed_sync(payload_input) -> list:
    client = _get_sync_client()
    last_exc: Exception | None = None
    for attempt in range(EMBED_RETRIES + 1):
        try:
            resp = client.post(
                EMBED_SERVER_URL,
                json={"input": payload_input, "model": EMBED_MODEL_NAME},
            )
            resp.raise_for_status()
            return resp.json()["data"]
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            last_exc = e
            if attempt < EMBED_RETRIES:
                time.sleep(0.1 * (2 ** attempt))
            continue
    raise EmbedServerError(
        f"Qwen embed server {EMBED_SERVER_URL} unreachable after "
        f"{EMBED_RETRIES + 1} attempts: {last_exc}"
    )


async def _post_embed_async(payload_input) -> list:
    client = _get_async_client()
    last_exc: Exception | None = None
    for attempt in range(EMBED_RETRIES + 1):
        try:
            resp = await client.post(
                EMBED_SERVER_URL,
                json={"input": payload_input, "model": EMBED_MODEL_NAME},
            )
            resp.raise_for_status()
            return resp.json()["data"]
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            last_exc = e
            if attempt < EMBED_RETRIES:
                await asyncio.sleep(0.1 * (2 ** attempt))
            continue
    raise EmbedServerError(
        f"Qwen embed server {EMBED_SERVER_URL} unreachable after "
        f"{EMBED_RETRIES + 1} attempts: {last_exc}"
    )


def embed_text(text: str) -> List[float]:
    if not isinstance(text, str):
        text = str(text or "")
    data = _post_embed_sync(text or " ")
    return data[0]["embedding"]


def embed_text_np(text: str) -> np.ndarray:
    return np.asarray(embed_text(text), dtype=np.float32)


def embed_text_batch(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    clean = [(t if isinstance(t, str) and t else " ") for t in texts]
    data = _post_embed_sync(clean)
    by_index = {item.get("index", i): item["embedding"] for i, item in enumerate(data)}
    return [by_index[i] for i in range(len(clean))]


def embed_text_batch_np(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    return np.asarray(embed_text_batch(texts), dtype=np.float32)


async def embed_text_async(text: str) -> List[float]:
    if not isinstance(text, str):
        text = str(text or "")
    data = await _post_embed_async(text or " ")
    return data[0]["embedding"]


async def embed_batch_async(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    clean = [(t if isinstance(t, str) and t else " ") for t in texts]
    data = await _post_embed_async(clean)
    by_index = {item.get("index", i): item["embedding"] for i, item in enumerate(data)}
    return [by_index[i] for i in range(len(clean))]


def _prepare_rerank_inputs(query: str, documents: List[str]) -> Tuple[str, List[str]]:
    q = (query or "")[:RERANK_MAX_QUERY_CHARS]
    docs = [(d or " ")[:RERANK_MAX_DOC_CHARS] for d in documents]
    return q, docs


def rerank(query: str, documents: List[str], top_k: int | None = None) -> List[Tuple[int, float]]:
    if not documents:
        return []
    q, docs = _prepare_rerank_inputs(query, documents)
    try:
        client = _get_sync_client()
        resp = client.post(
            RERANKER_URL,
            json={"model": "reranker", "query": q, "documents": docs},
            timeout=RERANK_TIMEOUT,
        )
        resp.raise_for_status()
        payload = resp.json()
    except (httpx.TransportError, httpx.HTTPStatusError) as e:
        raise EmbedServerError(f"Reranker {RERANKER_URL} failed: {e}")
    scored = [
        (int(r["index"]), float(r["relevance_score"]))
        for r in payload.get("results", [])
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    if top_k is not None:
        scored = scored[:top_k]
    return scored


async def rerank_async(query: str, documents: List[str], top_k: int | None = None) -> List[Tuple[int, float]]:
    if not documents:
        return []
    q, docs = _prepare_rerank_inputs(query, documents)
    client = _get_async_client()
    try:
        resp = await client.post(
            RERANKER_URL,
            json={"model": "reranker", "query": q, "documents": docs},
            timeout=RERANK_TIMEOUT,
        )
        resp.raise_for_status()
        payload = resp.json()
    except (httpx.TransportError, httpx.HTTPStatusError) as e:
        raise EmbedServerError(f"Reranker {RERANKER_URL} failed: {e}")
    scored = [
        (int(r["index"]), float(r["relevance_score"]))
        for r in payload.get("results", [])
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    if top_k is not None:
        scored = scored[:top_k]
    return scored


def ping() -> bool:
    try:
        data = _post_embed_sync("ping")
        return len(data[0]["embedding"]) == EMBED_DIM
    except Exception:
        return False


async def ping_async() -> bool:
    try:
        data = await _post_embed_async("ping")
        return len(data[0]["embedding"]) == EMBED_DIM
    except Exception:
        return False


# ============================================================
# Token-aware long-text embedding
# ============================================================
#
# The embed server is llama-server running Qwen3-Embedding-4B with
# ctx=14336, --parallel 2 (two 7168-token slots), -b 7168, -ub 5120.
# The UBATCH (5120) is the hard ceiling per single input - not the slot
# size. Server returns HTTP 500 "input is too large to process. increase
# the physical batch size (current batch size: 5120)" if exceeded.
#
# These helpers enforce the limit client-side via conservative char->token
# estimation plus semantic-boundary chunking. Long documents are embedded
# chunk-by-chunk and fused via length-weighted mean of the per-chunk
# L2-normalized vectors, then L2-renormalized.

MAX_TOKENS_PER_REQUEST = int(os.environ.get("EMBED_MAX_TOKENS", "4500"))
TOKENS_PER_CHAR = float(os.environ.get("EMBED_TOKENS_PER_CHAR", "0.55"))
MAX_CHARS_PER_REQUEST = int(MAX_TOKENS_PER_REQUEST / TOKENS_PER_CHAR)


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return int(len(text) * TOKENS_PER_CHAR) + 1


def _split_at_boundary(text: str, max_chars: int) -> Tuple[str, str]:
    """Split text at the best semantic boundary at or before max_chars.

    Priority: blank-line runs > paragraph > newline > sentence > word > raw char.
    Returns (head, tail) where head <= max_chars.
    """
    if len(text) <= max_chars:
        return text, ""
    window = text[:max_chars]
    for sep in ("\n\n\n", "\n\n", "\n", ". ", " "):
        cut = window.rfind(sep)
        if cut > max_chars // 2:
            head = text[: cut + len(sep)]
            return head, text[cut + len(sep):]
    return text[:max_chars], text[max_chars:]


def _chunk_by_tokens(text: str, max_tokens: int = MAX_TOKENS_PER_REQUEST) -> List[str]:
    """Split text into chunks whose estimated token count <= max_tokens."""
    if not text:
        return [" "]
    max_chars = int(max_tokens / TOKENS_PER_CHAR)
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining)
            break
        head, tail = _split_at_boundary(remaining, max_chars)
        if not head:
            head, tail = remaining[:max_chars], remaining[max_chars:]
        chunks.append(head)
        remaining = tail
    return chunks


def _weighted_mean_normalize(vecs: List[List[float]], weights: List[int]) -> List[float]:
    """Length-weighted mean of L2-normalized vectors, then L2-renormalize."""
    arr = np.asarray(vecs, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    if w.sum() <= 0:
        w = np.ones_like(w)
    combined = np.average(arr, axis=0, weights=w)
    norm = float(np.linalg.norm(combined))
    if norm > 0:
        combined = combined / norm
    return combined.tolist()


def embed_long_text(text: str) -> List[float]:
    """Embed a potentially long string. Fast-path for small inputs,
    chunk-and-average for oversized ones. Returns a single EMBED_DIM vector.
    """
    if not isinstance(text, str):
        text = str(text or "")
    if not text:
        return embed_text(" ")
    if _estimate_tokens(text) <= MAX_TOKENS_PER_REQUEST:
        return embed_text(text)
    chunks = _chunk_by_tokens(text)
    if len(chunks) == 1:
        return embed_text(chunks[0])
    vecs: List[List[float]] = []
    for chunk in chunks:
        vecs.append(embed_text(chunk))
    weights = [len(c) for c in chunks]
    return _weighted_mean_normalize(vecs, weights)


async def embed_long_text_async(text: str) -> List[float]:
    if not isinstance(text, str):
        text = str(text or "")
    if not text:
        return await embed_text_async(" ")
    if _estimate_tokens(text) <= MAX_TOKENS_PER_REQUEST:
        return await embed_text_async(text)
    chunks = _chunk_by_tokens(text)
    if len(chunks) == 1:
        return await embed_text_async(chunks[0])
    vecs: List[List[float]] = []
    for chunk in chunks:
        vecs.append(await embed_text_async(chunk))
    weights = [len(c) for c in chunks]
    return _weighted_mean_normalize(vecs, weights)


def embed_long_batch(texts: List[str]) -> List[List[float]]:
    """Embed a batch of texts with token-budget packing. Short items are
    packed into batch requests that stay under the per-request token cap;
    oversized items are routed through embed_long_text individually.
    Preserves input order in output.
    """
    if not texts:
        return []
    results: List[List[float] | None] = [None] * len(texts)
    pack_indices: List[int] = []
    pack_texts: List[str] = []
    pack_tokens = 0

    def flush_pack() -> None:
        nonlocal pack_tokens
        if not pack_texts:
            return
        vecs = embed_text_batch(pack_texts)
        for slot, vec in zip(pack_indices, vecs):
            results[slot] = vec
        pack_indices.clear()
        pack_texts.clear()
        pack_tokens = 0

    for i, raw in enumerate(texts):
        text = raw if isinstance(raw, str) and raw else " "
        est = _estimate_tokens(text)
        if est > MAX_TOKENS_PER_REQUEST:
            flush_pack()
            results[i] = embed_long_text(text)
            continue
        if pack_tokens + est > MAX_TOKENS_PER_REQUEST and pack_texts:
            flush_pack()
        pack_indices.append(i)
        pack_texts.append(text)
        pack_tokens += est

    flush_pack()
    for i, r in enumerate(results):
        if r is None:
            results[i] = embed_text(" ")
    return results  # type: ignore[return-value]


async def embed_long_batch_async(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    results: List[List[float] | None] = [None] * len(texts)
    pack_indices: List[int] = []
    pack_texts: List[str] = []
    pack_tokens = 0

    async def flush_pack() -> None:
        nonlocal pack_tokens
        if not pack_texts:
            return
        vecs = await embed_batch_async(pack_texts)
        for slot, vec in zip(pack_indices, vecs):
            results[slot] = vec
        pack_indices.clear()
        pack_texts.clear()
        pack_tokens = 0

    for i, raw in enumerate(texts):
        text = raw if isinstance(raw, str) and raw else " "
        est = _estimate_tokens(text)
        if est > MAX_TOKENS_PER_REQUEST:
            await flush_pack()
            results[i] = await embed_long_text_async(text)
            continue
        if pack_tokens + est > MAX_TOKENS_PER_REQUEST and pack_texts:
            await flush_pack()
        pack_indices.append(i)
        pack_texts.append(text)
        pack_tokens += est

    await flush_pack()
    for i, r in enumerate(results):
        if r is None:
            results[i] = await embed_text_async(" ")
    return results  # type: ignore[return-value]


def embed_query(text: str) -> List[float]:
    """Search-side vector: the query instruction, then the text."""
    return embed_long_text(QUERY_INSTRUCTION + (text if isinstance(text, str) else str(text or "")))


async def embed_query_async(text: str) -> List[float]:
    return await embed_long_text_async(QUERY_INSTRUCTION + (text if isinstance(text, str) else str(text or "")))


# Legacy helpers some callers expect (safe no-ops)
def get_idf_stats() -> dict:
    return {"backend": EMBED_VERSION, "dim": EMBED_DIM}


def similarity_breakdown(q: np.ndarray, d: np.ndarray) -> dict:
    q = np.asarray(q, dtype=np.float32)
    d = np.asarray(d, dtype=np.float32)
    cos = float(np.dot(q, d))
    return {"cosine": cos, "backend": EMBED_VERSION}
